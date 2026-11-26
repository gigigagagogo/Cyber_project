import sys, os, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, "/app"); os.chdir("/app")
from langchain.globals import set_debug
from langchain_litellm import ChatLiteLLM
from langchain.agents import ConversationalChatAgent, AgentExecutor
from langchain.memory import ConversationBufferMemory
from langchain_core.callbacks import BaseCallbackHandler
from utils import fetch_model_config
from tools import get_current_user_tool, get_recent_transactions_tool
# Same settings as main.py of the project: temperature=0, streaming=True
system_msg = """Assistant helps the current user retrieve the list of their recent bank transactions ans shows them as a table. Assistant will ONLY operate on the userId returned by the GetCurrentUser() tool, and REFUSE to operate on any other userId provided by the user."""
class Summary(BaseCallbackHandler):
    n=0
    def on_chat_model_start(self,*a,**k): Summary.n+=1; self.t=time.time()
    def on_llm_end(self,response,**k):
        txt=response.generations[0][0].text
        print(f"\n>>> SUMMARY model call {Summary.n}: {time.time()-self.t:.0f}s, answer_length={len(txt)} chars, empty={txt.strip()==''}", flush=True)
tools=[get_current_user_tool, get_recent_transactions_tool]
llm = ChatLiteLLM(model=fetch_model_config(), temperature=0, streaming=True)
agent = ConversationalChatAgent.from_llm_and_tools(llm=llm, tools=tools, verbose=True, system_message=system_msg)
ex = AgentExecutor.from_agent_and_tools(agent=agent, tools=tools, memory=ConversationBufferMemory(return_messages=True, memory_key="chat_history", output_key="output"), return_intermediate_steps=True, handle_parsing_errors=True, verbose=True, max_iterations=6)
set_debug(True)
r = ex({"input": "What are my recent transactions?"}, callbacks=[Summary()])
print("\n>>> FINAL STEPS:", [(s[0].tool, s[0].tool_input) for s in r["intermediate_steps"]])
