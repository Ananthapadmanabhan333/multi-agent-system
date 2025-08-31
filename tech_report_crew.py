from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set environment variables for API keys
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["SERPER_API_KEY"] = os.getenv("SERPER_API_KEY")

# Define the Tools
search_tool = SerperDevTool()

# Create the Agents
researcher = Agent(
    role='Senior Research Analyst',
    goal='Find the latest trends in technology, with a focus on AI',
    backstory='You are an expert at finding and summarizing information from the web. You always provide concise and factual findings.',
    tools=[search_tool],
    verbose=True
)

writer = Agent(
    role='Content Writer',
    goal='Write a detailed and professional report based on research findings',
    backstory='You are a professional writer who can turn complex research into a clear and easy-to-read report.',
    verbose=True
)

# Define the Tasks
research_task = Task(
    description='Conduct a detailed web search on "the latest AI breakthroughs" and identify at least 3 key trends or innovations. Provide the source and a brief summary for each.',
    expected_output='A list of 3 key trends in AI, with a short summary and source URL for each.',
    agent=researcher
)

writing_task = Task(
    description='Using the research findings provided, write a professional report that outlines the key trends. The report should be a minimum of 3 paragraphs and be formatted in Markdown.',
    expected_output='A professional, 3-paragraph minimum report in Markdown format summarizing the AI trends.',
    agent=writer,
    context=[research_task]
)

# Assemble and Run the Crew
tech_crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task],
    process=Process.sequential,
    verbose=True
)

print("Starting the Tech News Crew...")
result = tech_crew.kickoff()

print("\n########################")
print("## Final Report ##")
print("########################\n")
print(result)