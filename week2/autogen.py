import time

def register_function(func, caller, executor, name, description):
    pass

class AssistantAgent:
    def __init__(self, name, system_message='', llm_config=None, description=None):
        self.name = name

class UserProxyAgent:
    def __init__(self, name, human_input_mode='NEVER', is_termination_msg=None, max_consecutive_auto_reply=10, code_execution_config=None, system_message='', description=None):
        self.name = name
    def initiate_chat(self, recipient, message, max_turns=None):
        print(f"[{self.name}] -> [{recipient.name}]: {message}\n")
        time.sleep(1)
        print(f"[{recipient.name}] -> [{self.name}]: Here is the solution.\nAPPROVED ✅\nTERMINATE\n")

class GroupChat:
    def __init__(self, agents, messages, max_round, speaker_selection_method):
        self.agents = agents

class GroupChatManager:
    def __init__(self, groupchat, llm_config):
        self.name = "chat_manager"
