# Are the Campaigns Working?

### HackerRank Orchestrate – December 2026

A Python-based AI-assisted marketing campaign decision agent that analyzes campaign requests, evaluates available evidence, applies budget and eligibility constraints, and generates structured campaign allocation decisions.

## 1. Project Overview

Marketing teams need to decide which advertising campaigns and ad variations deserve budget allocation. Making these decisions requires analyzing campaign performance, available evidence, costs, eligibility requirements, and budget constraints.

The challenge was to develop an automated solution that processes campaign requests and available datasets, evaluates eligible advertising opportunities, and produces structured allocation decisions.

**Are the Campaigns Working?** is a Python-based campaign decision agent designed to support this process through evidence retrieval, metric analysis, constrained planning, and validation.

The solution also includes optional Google Gemini API integration for AI-assisted candidate ranking.

## 2. Problem Statement

The system receives marketing requests and supporting campaign data. It must analyze the available information and produce decisions while respecting the requirements of each request.

The main challenges include:

- Analyzing campaign requests and objectives.
- Retrieving relevant campaign and advertising evidence.
- Evaluating primary and secondary performance metrics.
- Handling confirmed, pending, unavailable, and incomplete information.
- Applying campaign eligibility and advertising constraints.
- Respecting budget limits and allocation requirements.
- Producing structured output in the required CSV format.
- Maintaining evidence references and decision explanations.

## 3. Key Features

- Campaign request processing.
- Evidence retrieval from structured datasets.
- Campaign and advertising performance analysis.
- Budget-aware allocation planning.
- Eligibility and scope validation.
- Handling of pending and uncertain metrics.
- Proposed test and comparison planning.
- Structured JSON data inside CSV output.
- Optional Gemini-assisted candidate ranking.
- Optional creative image inspection.
- Automated unit testing and output evaluation.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Google Gemini API | Optional AI-assisted reasoning |
| SQLite | Structured campaign and evidence data |
| CSV | Input requests and generated output |
| JSON | Structured decisions and evidence |
| Python unittest | Automated testing |
| Git and GitHub | Version control and source-code hosting |

The project uses Python standard-library modules for its core execution and HTTP communication.

## 5. Project Architecture

The application follows a modular architecture.

### Main Modules

**1. data.py – Data Processing and Retrieval**

- Loads marketing requests.
- Reads campaign and advertising information.
- Retrieves relevant evidence.
- Processes structured SQLite, CSV, and JSON data.
- Provides request-specific campaign context.

**2. planner.py – Campaign Analysis and Planning**

- Aggregates campaign evidence.
- Calculates candidate performance metrics.
- Evaluates eligibility.
- Handles confirmed and pending evidence.
- Applies campaign constraints.
- Constructs budget-aware allocation plans.
- Prepares comparisons and creative recommendations.

**3. agent.py – AI Agent Orchestration**

Coordinates the main decision workflow:

1. Retrieval
2. Analysis
3. Decision
4. Validation

It combines retrieved evidence, candidate analysis, planning, and validation into a structured decision process.

**4. llm.py – Gemini API Integration**

Provides optional integration with Google's Gemini API through its OpenAI-compatible endpoint.

The integration supports:

- AI-assisted candidate ranking.
- Request-specific contextual reasoning.
- Optional creative image inspection.
- Model usage tracking.

The application can also run without an LLM using its deterministic local baseline.

**5. main.py – Application Entry Point**

- Accepts command-line arguments.
- Loads the dataset.
- Runs the campaign agent.
- Generates structured CSV output.
- Supports deterministic and model-backed execution.
- Supports resuming from valid existing output rows.

**6. evaluation/main.py – Output Evaluator**

Checks generated output against structural and business constraints, including:

- Case coverage.
- Required JSON fields and data types.
- Valid allocation values.
- Campaign and advertising eligibility.
- Budget limits and reconciliation.
- Evidence references and cutoff visibility.
- Pending-result status.
- Proposed-test structure and budget requirements.

**7. tests/ – Automated Tests**

Contains unit tests for the planner, Gemini integration, and evaluation validation.

## 6. Agent Workflow

The application follows a four-stage workflow.

### Stage 1: Retrieval

Retrieves the campaign brief, request context, relevant advertising scopes, delivery records, and available performance evidence.

### Stage 2: Analysis

Analyzes retrieved information and evaluates campaign candidates using available performance metrics and eligibility requirements.

### Stage 3: Decision

Builds a campaign allocation plan. When Gemini is configured, it can assist with candidate ranking and contextual reasoning. Without Gemini, the deterministic planner handles the decision process.

### Stage 4: Validation

Validates the generated plan before returning the result, helping ensure that allocations and decisions respect the relevant constraints.

## 7. Gemini API Integration

The project supports optional Google Gemini API integration.

**Default model:** `gemini-2.5-flash`

**API endpoint:**

`https://generativelanguage.googleapis.com/v1beta/openai`

The application reads configuration from environment variables:

- `GEMINI_API_KEY`
- `GEMINI_MODEL`
- `GEMINI_VISION_MODEL`
- `GEMINI_INPUT_USD_PER_1M`
- `GEMINI_OUTPUT_USD_PER_1M`

Gemini integration is optional. The deterministic local baseline does not require an API key.

**Security:** API keys must be configured through environment variables. Never commit actual API keys, passwords, or secret credentials to GitHub.

## 8. Installation and Setup

### Requirements

- Python 3.10 or later.
- Git.
- The challenge dataset and its required files.
- Google Gemini API key only for model-backed execution.

### Clone the Repository

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/are-the-campaigns-working.git
cd are-the-campaigns-working
```

### Verify Python

```bash
python --version
```

The core application uses Python standard-library modules, so no external Python package installation is required for the basic execution.

Make sure the original challenge dataset is available in the expected `dataset/` directory.

## 9. Running the Project

### Deterministic Local Execution

Run from the repository root:

```bash
python code/main.py --no-llm --output output.csv
```

This runs the local deterministic baseline without making Gemini API calls.

### Model-Backed Execution

Configure your API key in PowerShell:

```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
```

Then execute:

```powershell
python code/main.py --output output.csv
```

The default model is `gemini-2.5-flash`. You can optionally configure another supported model using `GEMINI_MODEL`.

Do not replace the placeholder with an actual API key in this README.

### Optional Creative Image Inspection

Configure both the Gemini API key and vision model:

```powershell
$env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
$env:GEMINI_VISION_MODEL = "YOUR_SUPPORTED_VISION_MODEL"
```

Run:

```powershell
python code/main.py --vision --output output.csv
```

### Resume Execution

```powershell
python code/main.py --resume --output output.csv
```

This option continues from valid rows already present in the output file.

## 10. Running Unit Tests

From the `code/` directory:

```powershell
python -m unittest discover -s tests -v
```

The project development test run reported **19 tests passed**.

## 11. Evaluating the Output

From the repository root, run:

```powershell
python code/evaluation/main.py
```

The evaluator checks the generated output against the challenge's structural and constraint requirements.

### Final Reported Evaluation

| Metric | Result |
|---|---:|
| Total output rows evaluated | 500 |
| Passed | 484 |
| Failed | 16 |
| Pass rate | 96.8% |

The final reported evaluation was **484 passed and 16 failed out of 500 output rows**.

The output was evaluated successfully as a complete run, but it did not pass every evaluation check. The project does not claim 100% evaluation success.

The evaluator checks structural correctness and specified constraints. It does not independently establish the correctness of every metric calculation or the quality of every rationale and creative analysis.

## 12. Output Format

The application generates `output.csv`.

The output includes:

- `case_id`
- `allocations_json`
- `unallocated_budget_usd`
- `decision_metrics_json`
- `creative_recommendations_json`
- `comparisons_json`
- `evidence_refs_json`
- `rationale`

The JSON fields contain structured campaign decisions, allocation details, supporting evidence, and explanations.

## 13. Limitations

- The final reported evaluation contained 16 failed checks.
- The quality of decisions depends on the completeness and reliability of available evidence.
- Pending or unavailable information can limit the strength of a decision.
- Gemini-assisted reasoning requires a valid API key and network access.
- The deterministic baseline does not use an LLM for candidate ranking.
- The evaluator does not independently verify every business interpretation or metric calculation.

## 14. Learning Outcomes

Working on this challenge provided practical experience in:

- Python application development.
- Modular software architecture.
- AI and API integration.
- Data processing and evidence retrieval.
- Rule-based decision-making.
- Budget and constraint handling.
- Automated testing and debugging.
- CSV and JSON processing.
- Validation and reliability improvement.
- Technical problem-solving under time constraints.

## 15. Acknowledgement

Thank you to **HackerRank** for providing the Orchestrate December 2026 challenge and the opportunity to develop a practical solution to a real-world marketing decision problem.

---

**Project:** Are the Campaigns Working?
**Challenge:** HackerRank Orchestrate – December 2026
**Primary Language:** Python
**AI Integration:** Google Gemini API (optional)
**Final Reported Evaluation:** 484/500 passed