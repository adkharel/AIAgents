import os
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
# from langchain.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain.agents import AgentType
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st

# Load environment variables
from dotenv import load_dotenv
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
np.random.seed(42)
# llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
# response = llm.invoke("What is the capital of France?")
# print(response.content)


##### Let's create a Streamlit app to upload a file and use it with the agent #####
uploaded_file = st.file_uploader("Upload a file", type=["csv", "xlsx", "json"]) 
if uploaded_file is not None:
    try:
        filetype = uploaded_file.name.split('.')[-1]
        if filetype == 'csv':
            dataframe = pd.read_csv(uploaded_file)
        elif filetype == 'xlsx':
            dataframe = pd.read_excel(uploaded_file)
        elif filetype == 'json':
            json_string = uploaded_file.read().decode("utf-8")
            data = pd.read_json(json_string)
            dataframe = pd.json_normalize(data)
    except Exception as e:
        st.error(f"Error reading file: {e}")
##### end of code that creates a Streamlit app to upload a file #####

## Create the pandas dataframe agent
    # llm = ChatOpenAI(temperature=0, model_name="gpt-4o")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    agent = create_pandas_dataframe_agent(llm, dataframe, verbose=True, allow_dangerous_code=True, agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION)
    
    # Input text box to ask questions
    user_input = st.text_input("Ask a question about your data:")
    if user_input:
        try:
            response = agent.invoke({
                "input": user_input,
                "agent_scratchpad": f"Human: {user_input}\nAI: To answer this question, I need to use Python to analyze the dataframe. I'll use the python_repl_ast tool.\n\nAction: python_repl_ast\nAction Input: ",
    })

            st.write(response)
            if "describe" in user_input.lower():
                st.write("Here is a description of the dataframe:")
                st.write(dataframe.describe())
            elif "show" in user_input.lower() or "display" in user_input.lower():
                st.write("Here is the dataframe:")
                st.dataframe(dataframe.head())  # Display the first few rows of the dataframe
            elif "columns" in user_input.lower():
                st.write("Here are the columns in the dataframe:")
                st.write(dataframe.columns.tolist())
            elif user_input.lower().startswith(("what", "how", "why")):
                st.subheader("Your Answer")
                st.info(response['output']) # st.info is great for styled text
            
        except Exception as e:
            st.error(f"Error processing your request: {e}")

