# Chatbot Evaluation Framework

This repository contains a comprehensive, automated framework for evaluating the performance of a conversational AI agent designed for empathetic communication with teenagers. It uses a scenario-based approach, an AI-powered user simulator, and an AI-based evaluator to provide consistent and repeatable testing.

## Features

- **Scenario-Based Testing**: Define a wide range of test cases in a simple CSV file (`scenarios.csv`), including user personas, situations, and initial prompts.
- **AI-Powered User Simulation**: The test runner uses a separate LLM to simulate a teenager's responses, creating dynamic and realistic conversations.
- **LLM-as-Judge Evaluation**: A dedicated evaluator LLM scores each conversation against a detailed, customizable rubric (`evaluation_metric.md`).
- **Structured Reporting**: Test results are saved in a structured `results.csv` file, with each evaluation criterion in its own column for easy analysis.
- **Detailed Transcripts**: Full conversation transcripts, including the final evaluation, are saved for each test run, allowing for in-depth qualitative analysis.
- **Robust Error Handling**: The test runner includes exponential backoff retry logic to handle API rate limits gracefully.

## Project Structure

```
.
├── .env                  # For storing API keys and other secrets
├── README.md             # This file
├── basic_prompt.txt      # The base system prompt for the chatbot
├── evaluation_metric.md  # The rubric used by the evaluator model
├── requirements.txt      # Python dependencies for the project
├── results.csv           # A log of all evaluation scores
├── scenarios.csv         # The list of test cases to be run
├── test_runner.py        # The main script for the automated evaluation
└── transcripts/          # A directory where all conversation logs are saved
```

## Getting Started

Follow these steps to set up and run the automated evaluation framework.

### 1. Set Up Your Environment

It is recommended to use a Conda environment to manage the project's dependencies.

```bash
# Create and activate a new Conda environment
conda create --name chatbot-eval python=3.11
conda activate chatbot-eval
```

### 2. Install Dependencies

Install all the necessary Python packages from the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

### 3. Configure Your API Key

The script requires a Google AI API key to interact with the Gemini models.

1.  Create a file named `.env` in the root of the project.
2.  Add your API key to the `.env` file like this:
    ```
    GOOGLE_API_KEY="YOUR_API_KEY_HERE"
    ```

## Running the Tests

To run the full evaluation suite, execute the `test_runner.py` script from your terminal:

```bash
python test_runner.py
```

The script will then:
1.  Read the scenarios from `scenarios.csv`.
2.  For each scenario, run a simulated conversation between the user and the chatbot.
3.  Evaluate the conversation using the criteria in `evaluation_metric.md`.
4.  Save the transcript and results.

## Understanding the Output

After a successful run, you will find two main outputs:

-   **Individual Transcripts**: In the `transcripts/` directory, you will find a `.txt` file for each scenario that was run. Each file contains the full conversation and the detailed JSON evaluation at the end.
-   **Aggregated Results**: A `results.csv` file will be created or updated in the root directory. This file contains a summary of all the scores for each test run, making it easy to track performance and regressions over time.
