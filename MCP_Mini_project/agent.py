import asyncio 
from pathlib import Path
from langgraph.graph import StateGraph,MessagesState,START
from langchain.messages import SystemMessage,HumanMessage
from langchain_groq import ChatGroq
from langchain.mcp import MCPAdapter
from langgraph.prebuilt import ToolNode,tools_condition
from dotenv import load_dotenv
load_dotenv()
llm=ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)
config = {
    "mcpServers": {
        "files": {
            "command": "uv",
            "args": ["run", "python", "server.py"]
        },
        "database": {
            "command": "uv",
            "args": ["run", "python", "database_server.py"]
        }
    }
}
async def main():
    async with MCPAdapter(config) as adapter:
        tools=await adapter.list_tools()
        for tool in tools:
            print('-',tool.name)
        llm_with_tools=llm.bind_tools(tools)
        def call_model(state:MessagesState):
            response=llm_with_tools.invoke(
                state['messages']
            )
            return {'messages':response}
        graph=StateGraph(MessagesState)
        graph.add_node('agent',call_model)
        graph.add_node('tools',ToolNode(tools))
        graph.add_edge(START,'agent')
        graph.add_conditional_edges(
            'agent',
            tools_condition
        )
        graph.add_edge('tools','agent')
        g=graph.compile()
        user_request='Find all files containing the word Python. '
        result=await g.ainvoke({
            "messages":[
                SystemMessage(
                    content="You are a helpful file assistant. "
                    "Use the available tools when needed. "
                    "Never invent file names or tool results."
                ),
                HumanMessage(content=user_request)
            ]
        })
        print('\nUser:',user_request)
        print('\n AI Response')
        print(result['messages'][-1].content)
        
        
if __name__=='__main__':
    asyncio.run(main())
