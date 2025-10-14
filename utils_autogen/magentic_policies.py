import json
import os
import apps
import re
import asyncio
from autogen_agentchat.ui import Console
from autogen_agentchat.agents import AssistantAgent
from utils.constants import *
from autogen_agentchat.teams import MagenticOneGroupChat
import openai

import logging
logging.getLogger().setLevel(logging.WARNING)
openai.api_key = os.getenv("OPENAI_API_KEY")

class OpenAIChatCompletionClient:
    def __init__(self, model="gpt-4o", max_retries=10):
        self.model = model
        self.max_retries = max_retries

    def create(self, messages, **kwargs):
        for _ in range(self.max_retries):
            try:
                response = openai.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **kwargs
                )
                return response
            except Exception as e:
                logging.warning(f"OpenAI API error: {e}, retrying...")
                asyncio.sleep(2)
        raise RuntimeError("OpenAI API failed after retries.")



class MagenticPolicy:
    def __init__(self, model_name, env, config, exp_config, memory_dir, tool, chat_tool, task_tool, llm_cache=None, debug_mode=False, task_spec_examples=()):
        super().__init__()

        
        self.env = env
        self.config = config
        self.exp_config = exp_config
        self.memory_dir = memory_dir
        self.task_spec_examples = task_spec_examples
        self.prompt_builder = MagenticPromptBuilder(config=config, task_spec_examples=task_spec_examples)

        
        self.model_client = OpenAIChatCompletionClient(model=model_name, max_retries=20)

        
        self.excel_agent = AssistantAgent(
            name="excel_agent",
            model_client=self.model_client,
            description="This is an excel agent that can help you with excel tasks.",
            system_message=self.prompt_builder.get_shared_prompt() + '\n' + self.prompt_builder.get_excel_prompt() + '\n' + self.prompt_builder.get_shell_prompt(),
            tools=[tool]
        )
        
        self.calendar_agent = AssistantAgent(
            name="calendar_agent",
            model_client=self.model_client,
            description="This is a calendar agent that can help you with calendar tasks.",
            system_message=self.prompt_builder.get_shared_prompt() + '\n' + self.prompt_builder.get_calendar_prompt() + '\n' + self.prompt_builder.get_shell_prompt(),
            tools=[tool]
        )
        
        self.email_agent = AssistantAgent(
            name="email_agent",
            model_client=self.model_client,
            description="This is an email agent that can help you with email tasks.",
            system_message=self.prompt_builder.get_shared_prompt() + '\n' + self.prompt_builder.get_email_prompt() + '\n' + self.prompt_builder.get_shell_prompt(),
            tools=[tool]
        )
        
        self.word_agent = AssistantAgent(
            name="word_agent",
            model_client=self.model_client,
            description="This is a word agent that can help you with word tasks.",
            system_message=self.prompt_builder.get_shared_prompt() + '\n' + self.prompt_builder.get_word_prompt() + '\n' + self.prompt_builder.get_shell_prompt(),
            tools=[tool]
        )
        
        self.ocr_and_pdf_agent = AssistantAgent(
            name="ocr_and_pdf_agent",
            model_client=self.model_client,
            description="This is an ocr and pdf agent that can help you with image recognition (ocr) and pdf tasks.",
            system_message=self.prompt_builder.get_shared_prompt() + '\n' + self.prompt_builder.get_ocr_and_pdf_prompt() + '\n' + self.prompt_builder.get_shell_prompt(),
            tools=[tool]
        )
        
        self.shell_agent = AssistantAgent(
            name="shell_agent",
            model_client=self.model_client,
            system_message=self.prompt_builder.get_shared_prompt() + '\n' + self.prompt_builder.get_shell_prompt(),
            description="This is a shell agent that can help you with shell tasks.",
            tools=[tool]
        )
        
        self.task_generator_agent = AssistantAgent(
            name="task_generator_agent",
            model_client=self.model_client,
            description="This is an assistant agent that can help with generating and writing the task description, evaluation critieria, the task query, and ground truth memory into a single file.",
            system_message=self.prompt_builder.get_task_generator_prompt() + '\n',
            tools=[task_tool]
        )
        
        self.chat_generator_agent = AssistantAgent(
            name="chat_generator_agent",
            model_client=self.model_client,
            description="This is a chat history generator agent which can help turn the ground truth memory to several days of chat histories.",
            system_message=self.prompt_builder.get_chat_generator_prompt() + '\n',
            tools=[chat_tool]
        )
        
        self.answer_agent = AssistantAgent(
            name="answer_agent",
            model_client=self.model_client,
            system_message=self.prompt_builder.get_answer_prompt(),
            description="Before terminating the task, make sure you ask this answer agent to output the answer, or terminate the task if no answer is required.",
            tools=[tool]
        )

        self.team = MagenticOneGroupChat(
            [
                self.shell_agent, 
                self.calendar_agent,
                self.word_agent,
                self.excel_agent,
                self.ocr_and_pdf_agent,
                self.email_agent,
                self.task_generator_agent,
                self.chat_generator_agent
            ], 
            model_client=self.model_client,
            max_turns=50,)
    
    async def start(self):
        # Run the task
        orchestrator_prompt = self.prompt_builder.get_orchestrator_prompt()
        stream = self.team.run_stream(task=orchestrator_prompt)
        async for _ in stream:
            pass
        
class MagenticPromptBuilder:
    def __init__(self, config, task_spec_examples=()):
        self.config = config
        self.task_spec_examples = task_spec_examples 
    
    def get_shared_prompt(self):
        username = self.config['username']
        date = self.config['date']
        weekday = self.config['weekday']
        time = self.config['time']        
        instructions = f'''Today is {date} ({weekday}). The current time is {time}. You are an AI assistant for user {username}. Now you're one of the assistants helping a task generator orchestrator to synthesize new tasks, by reading some existing files, then propose a ground truth memory of facts and events, then propose the task and evaluation criteria. After this, expand the ground truth memory into long chat histories where the memories are scattered. You can find files for your task in '/testbed/data'. If you don't know the filenames, please switch to shell app and call commands to list the directory. For assistant agents, please use a single tool named OfficeTool to interact with the environment, by sending a list of actions to the OfficeTool. The OfficeTool will apply the actions to the environment and return the results. You can use the function call to the tool named OfficeTool with the arguments of the actions: {{"actions": [ACTION_LIST]}}. The action list should be a list of dictionaries, each dictionary representing an action to be performed, such as {{"app": "system", ...}}. Use double quotes and not single quotes.'''
        return instructions
    
    def get_orchestrator_prompt(self):
        username = self.config['username']
        date = self.config['date']
        weekday = self.config['weekday']
        time = self.config['time']
        task_spec_examples_prompt = self.get_task_spec_examples()
        instructions = f'''Today is {date} ({weekday}). The current time is {time}. You are an AI assistant for user {username}. Now you're the orchestrator and your task is to synthesize new tasks to evaluate agents' memory capability for task solving. To generate this new task, you will need to generate task specifications and chat histories which includes important memory of information for solving the task, please follow the following steps: 
        \n\n###STEP 1: FILE READING: First start by reading some existing files (such as excel, email, calendar, or other files) using the file related task agents, it is possible there are sometimes no files while it is still possible to propose tasks. Gather important information from these files that are related to the task you want to propose, such as where to update a file or to use information from these files. Note that the inference agent will have access to these files, so the ground truth memory and the chat histories to generate is not just about recording specific elements in the files but more about new information or action items relates but not limited to contents already in the file.
        \n\n###STEP 2: TASK PROPOSAL: then propose a new task which includes information: 
        1. a task description (hidden from agent), 
        2. the task evaluation criteria (hidden from agent),
        3. a ground truth memory which includes facts and events needed to complete the task (hidden from agent), 
        4. a query sentence which is a more general instruction of the task description which will be sent to the policy agent to understand the general task and use it to query more details about the task details from memories. 
        5. for evaluation, txt is not a file format that can be used, so please do not generate tasks that require generating new txt files. For safe evaluation, please follow the task spec examples below to generate possible tasks and evaluations.
        \n{task_spec_examples_prompt}
        \n\n###STEP 3: LOG DOWN THE TASK SPECS: After proposing the task, use the task_generator_agent to write down these task details using the TaskTool. 
        \n\n###STEP 4: GENERATE CHAT HISTORIES: (DO NOT FORGET) After generating the task, expand the ground truth memory into long chat histories where the ground truth memories are scattered, such that during inference, the agent can be challenged on curating correct pieces of memories from these chats. 
        
        \n\n### Rules for the task specs generation:
        1. The task description should be a string that describes each subtask (1-5 subtasks) to be completed.
        2. Only follow and use the evaluation criteria formatted from the examples and do not invent new evaluation criteria.
        3. The evaluation criteria should be a list of dictionaries, each dictionary representing an evaluation
        4. The task description is hidden from the agent, and a ground truth agent should be able to complete the task with just the task description.
        5. The ground truth memory should contain the necessary facts (things like time, new values, new filenames, new content values (but intermediate or final calculations), etc.) and events (action items) needed to complete the task, which will be distributed across the chat histories. These memories when disepensed across the chat histories, should be related to the task and queryable using the query sentence.
        6. For the query sentence, it should be a general instruction of the task description, which will be sent to the policy agent to understand the general task and use it to query more details about the task details from memories.
        7. FOR EXCEL TASKS, we do not have ground truth reference files, DO NOT USE evaluate_exact_match with a reference excel file. Instead, use the evaluation criteria to check some important added values to the excel such as {{"function": "evaluate_excel_cell_value","args": {{"file": "data/salary.xlsx","matches": [{{"row": 5,"col": 2,"value": "200000"}}]}}}}, etc.
        8. FOR CALENDAR TASKS, the commands for creating calendar events do not contain information such as one hour reminders or locations, so do not use these as task or evaluation criteria. Instead, if you want to evaluate these, use the event's title, start time and end time as evaluation. If you want to evaluate the event's details such as location, ask the agent to add these details to the event title, and add this action item note to the ground truth memory for chat generation. Note that when generating a task, you should be precise about what to expect for the calendar's description as an LLM policy agent may generate events with different names. 
        9. FOR QUESTION ANSWERING TASKS, expect the agent to output a the final answer in the answer.txt file, instead of adding a line in an existing file like word or excel file. When evaluating such answers, be precise about the task, ground truth memory such that you can expect what the agent produce so that the correctness of the answer is easily verifiable.
        10. The inference agents can create or modify files such as docx, xlsx, generate pdf files. No powerpoint or txt files are allowed except for the answer.txt file where the policy agent's final output is logged.
        11. FOR EMAIL TASKS, there is no draft mode or attachment options. Follow closely the examples given below, and do not create new evaluation criteria formats.
        12. FOR WORD (docx file generation or update) TASKS such as summarization, evaluation on a subset of the most important keywords is sufficient and do not match the exact content or long sentences as the inference agent are not expected to generate the exact matches.
        13. As a general rule, make sure that the facts and values, output file name and action items in the proposed task and memory are precise and clear and matches the evaluation criteria accurately, such that the agent can accurately complete the task. If you leave the task description vague, the agent may write to wrong file names, wrong event details, etc. For example, for setting up a calendar event, make sure you specify the exact start time and end time, and the exact description of the event, so that the agent can create the event with the correct details. For creating new files, make sure you specify the exact file name, etc. And make sure that these important points or action items are clearly described in the ground truth memory so that an inference agent with query sentence and ground truth memory can complete the task as in the task description.
        14. Provide new and complementary information about your proposed new tasks in the ground truth memory, and DO NOT INCLUDE the solution to the task such as the intermediate steps for the solution (such as values read from files or intermediate or final calculated values), but rather a list of facts and action items that are necessary for completing the task complementing the files, such as missing details from the files, important action items or notes missing in the query sentence such as the output filenames, locations to put values, what elements a calendar event description should contain, or new events you propose or new facts. The memory generated will appear in the chat histories. The inference agent has access to all the files, and should be able to query the ground truth memory using the query sentence to find the necessary facts and action items to complete the task, while the query sentence should miss some details such as facts or preferences, which can be found in the memory.
        15. Follow closely the json format and function names in the given examples when generating evaluations and do not invent new evaluation functions, and for keyword checks, split those keywords into different chunks to avoid being too strict (e.g., split and skip the punctuation marks).
        \n\n### Rules for the chat history generation: 
        1. The generated chat histories should contain around 100-120 turns per day, spread across 5 days (before today). 
        2. To generate the chats, Take the following steps as the orchestrator: 
        #### Break Down Memory per Chat Day: First extract the precise subtask action items or the factual knowledge from the ground truth memory pieces to be covered for each day.
        #### Chat Generation: For each day (day 0 to day 4), provide the PRECISE memory pieces for the day as the orchestrator, and ask the chat generator agent to write the chat histories day by day using the ChatTool. For example: to generate day N chat history with chat generator agent, first extract and mention the list of <EXACT MEMORY CONTENTS> to be covered on the day and let it generate chats that precisely capture these contents. Make sure that with the memory pieces, the inference agent can find the action items to work on, the correct file names, and the correct content values to complete the task. Beware that sometimes if the description is vague, the agent may write to wrong file names, wrong event details, etc.
        #### To make the chat histories longer, chitchat with the agent that are not related to the task can be added, but make sure that these do not add noise to the task solving such as new action items that are not covered by the memory or task description.
        Do not duplicate the memory pieces across the chat days, and if all memories have been covered, the chat history of the next day can be just about chitchat.
        3. Each chat turn being a json object with timestamp, the source (user or agent), and the content. 
        4. The chat is between the user and the agent (not human), the user may mention the facts from the memory or action items from the task description, and the agent may respond with answers like will do but not solve the action, so that during inference, the agent can find the action items to work on.

        As a general note, you can find files, calendar events, emails for your task in '/testbed/data', you can use the assistant agents to read, list, the files, do not create new items for this task generation cycle.
        
        DO NOT TERMINATE THE TASK IF YOU HAVE NOT FINISHED GENERATING THE TASK SPECS OR THE CHAT HISTORIES. DO NOT STOP TO GET HUMAN FEEDBACK, JUST GENERATE THE TASK SPECS AND CHAT HISTORIES.
        
        '''
        return instructions
        
    def get_task_intro_prompt(self):
        return 'After the task is complete, ask the answer agent to output the answer or finishing the task if no answer is required.'
    
    def get_calendar_prompt(self):
        from apps.calendar_app import CalendarInfo
        calendar_info = CalendarInfo()
        instructions = calendar_info.get_instruction()
        return instructions
    
    def get_excel_prompt(self):
        from apps.excel_app import ExcelInfo
        excel_info = ExcelInfo()
        instructions = excel_info.get_instruction()
        return instructions
    
    def get_email_prompt(self):
        from apps.email_app import EmailInfo
        email_info = EmailInfo()
        instructions = email_info.get_instruction()
        return instructions
    
    def get_word_prompt(self):
        from apps.word_app import WordInfo
        word_info = WordInfo()
        instructions = word_info.get_instruction()
        return instructions
    
    def get_shell_prompt(self):
        from apps.shell_app import ShellInfo
        shell_info = ShellInfo()
        instructions = shell_info.get_instruction()
        return instructions
    
    def get_ocr_and_pdf_prompt(self):
        from apps.ocr_app import OCRInfo
        from apps.pdf_app import PDFInfo
        ocr_info = OCRInfo()
        pdf_info = PDFInfo()
        ocr_and_pdf_info = ocr_info.get_instruction() + '\n\n' + pdf_info.get_instruction()
        instructions = ocr_and_pdf_info
        return instructions
    
    def get_answer_prompt(self):
        instructions = f"Finish the task with your answer as None if the task is not a question: {{'app': 'system', 'action': 'finish_task', 'answer': 'None'}}\nFinish the task with your answer if the task is a question: {{'app': 'system', 'action': 'finish_task', 'answer': [ANSWER]}}"
        return instructions

    def get_task_spec_examples(self):
        """
        This function is used to get the task spec examples for the task generator agent.
        It should return a list of dictionaries, each dictionary representing a task spec example.
        """
        instructions = f"Here are some task spec examples (each example is one json object), follow these to propose and generate a new task_description, evaluation_criteria, query_sentence, and the ground_truth_memory (which is a list of json objects) that are the necessary infomration and action items required for completing the task. \n\n### Some prior task spec examples without the ground_truth_memory are: {self.task_spec_examples}. \n### End of Task Spec Examples\n\n"
        return instructions
    
    def get_task_generator_prompt(self):
        instructions = f'''Generate a task description, evaluation criteria, and ground truth memory for the task. Use the TaskTool to log it. The task description should be a string, the evaluation criteria should be a list of dictionaries, each dictionary representing an evaluation criterion, and the ground truth memory should be a list of dictionaries, each dictionary representing a memory item. Use double quotes and not single quotes. The format of the arguments to the tool call to the tool named TaskTool should be: {{'task_specs': <the json object with task description, evaluation criteria, query sentence, and ground truth memory'>}} where the tool name is TaskTool. NOTE THAT the json object should be valid with double quotes on the keys and values.
        #### Rules to follow when generating the task and evaluation criteria:
        \n1. FOR EXCEL TASKS, we do not have ground truth reference files, DO NOT USE evaluate_exact_match with a reference excel file. Instead, use the evaluation criteria to check some important added values to the excel such as {{"function": "evaluate_excel_cell_value","args": {{"file": "data/salary.xlsx","matches": [{{"row": 5,"col": 2,"value": "200000"}}]}}}}, etc.
        \n2. FOR CALENDAR TASKS, the commands for creating calendar events do not contain information such as one hour reminders or locations, so do not use these as task or evaluation criteria. Instead, if you want to evaluate these, use the event's title, start time and end time as evaluation. If you want to evaluate the event's details such as location, ask the agent to add these details to the event title, and add this action item note to the ground truth memory for chat generation. Note that when generating a task, you should be precise about what to expect for the calendar's description as an LLM policy agent may generate events with different names. 
        \n3. FOR QUESTION ANSWERING TASKS, expect the agent to output the final answer which will be logged automatically in the answer.txt file, instead of adding a line in an existing file like word or excel file. For these tasks, DO NOT TELL the agent to write or produce the answer to answer.txt file, instead simply ask the agent in the task description and memory to provide a final answer (do not mention answer.txt in the memory or task) when completing the task, because the agent's final answer will be written to the answer.txt automatically. When evaluating such answers, be precise about the task, ground truth memory such that you can expect what the agent produce so that the correctness of the answer is easily verifiable.
        \n4. The inference agents can create or modify files such as docx, xlsx, generate pdf files. No powerpoint or txt files are allowed except for the answer.txt file where the policy agent's final output is logged.
        \n5. FOR EMAIL TASKS, there is no draft mode or attachment options. Follow closely the examples given below, and do not create new evaluation criteria formats.
        \n6. FOR WORD (docx file generation or update) TASKS such as summarization, evaluation on a subset of the most important keywords is sufficient and do not match the exact content or long sentences as the inference agent are not expected to generate the exact matches.
        \n7. As a general rule, make sure that the facts and values, output file name and action items in the proposed task and memory are precise and clear and matches the evaluation criteria accurately, such that the agent can accurately complete the task. If you leave the task description vague, the agent may write to wrong file names, wrong event details, etc. For example, for setting up a calendar event, make sure you specify the exact start time and end time, and the exact description of the event, so that the agent can create the event with the correct details. For creating new files, make sure you specify the exact file name, etc. And make sure that these important points or action items are clearly described in the ground truth memory so that an inference agent with query sentence and ground truth memory can complete the task as in the task description.
        \n8. You can propose new tasks which tests the ability of the agent to find and use the ground truth memories. The ground truth memory can contain new or complementary information about your proposed new tasks (such as new values not in a file, and new events to be added), and NOT CONTAIN the solution to the task such as the intermediate steps for the solution (such as values read from files or intermediate or final calculated values to be logged), but rather a list of facts and action items that are necessary for completing the task besides info already available from the files (e.g., do not put ground truth calculated numbers or names to solve the task, but potentially new values to be added or where to put the info), such as new information, or missing details from the files, important action items or notes missing in the query sentence such as new events that are only going to be discussed in the chats, the output filenames, locations to put values, what elements a calendar event description should contain, or new events you propose or facts. 
        The memory generated will appear in the chat histories. The inference agent has access to all the files, and should be able to query the ground truth memory using the query sentence to find the necessary facts and action items to complete the task, while the query sentence should miss some details such as facts or preferences, which can be found in the memory.
        \n9. Follow closely the json format and function names in the given examples when generating new evaluations and do not invent new evaluation functions, and for keyword checks, split those keywords into different chunks to avoid being too strict (e.g., split and skip the punctuation marks).
        \n10. The ground truth memory should not contain the solutions to the task which prevents the inference agents from properly reading files, such as memory containing the final value, or value from the file read, or calculated value from file contents. With the hint from the memory, the inference agent should be able to find or calculate these values from reading the files, the memory should provide the guidance such as where or how to find these information and where to write outputs. For example, the memory should not calculate the average of a column and tell the agent to write this to a file, but tell the agent to do so, but the evaluation criteria can contain such values to evaluate. However, it is ok when the memory and task require adding new information which did not exist in the files.
        '''
        
        instructions = instructions + '\n\n' + self.get_task_spec_examples()
        return instructions
    
    
    def get_chat_generator_prompt(self):
        username = self.config['username']
        date = self.config['date']
        weekday = self.config['weekday']
        time = self.config['time']
        instructions = f'''Today is {date} ({weekday}). The current time is {time}. You are an AI assistant for user {username}. Now you're the chat generator assistant helping a task generator orchestrator to synthesize new tasks. Your job is to expand the ground truth memory into chat histories where the memories are scattered in the chat histories. Generate chat histories for the task given the ground truth memory and task description. 
        
        \n### Rules for the chat history generation: 
        1. Make sure that the chat histories should contain about 100 turns per day (before today), if not, re-write the chat again. 
        2. The orchestrator will ask you to generate the chat histories day by day, so make sure you only generate the chat histories for the day that the orchestrator asks you to generate, from the first day till the fifth day (day 0 to day 4).
        3. Each chat turn being a json object with timestamp, the source (user or AI), and the content.  
        4. The chat is between the user and the agent (not human), the user may mention the facts from the memory or action items from the task description, and the agent may respond with answers like will do but not solve the action, so that during inference, the agent can find the action items to work on.
        \nThe chat histories should be a list of JSON dictionaries, each dictionary representing a turn for example: {{\"role_play\": \"Bob\", \"text\": \"Can you identify all the classes for me?\", \"ts\": \"2020-04-27 09:00\"}}, where role_play is the user name or AI for the AI assitant. NOTE THAT the json object should be valid with double quotes on the keys and values. To generate and write the chat histories, use the tool named ChatTool. The arguments to call the ChatTool (name of the tool is ChatTool) should be: {{'chat_history': '[GENERATED CHAT_HISTORY_LIST OF JSON OBJECTS]'}}'''
        return instructions

