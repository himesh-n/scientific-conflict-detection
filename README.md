## Assignment 1: Reproducing the experiments

This experiment compares zero-shot and one-shot prompting on three scientific paper pairs.

Both strategies receive the same paper titles and abstracts. One-shot
prompting additionally includes a fixed hypothetical worked example.
Gold labels are used only for evaluation and are not sent to the model.

### 1. Set up the project

Clone this repository and open its root directory.

Create and activate a Python virtual environment

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

### 2. Configure the API key

The experiments use the Groq API. A Groq API key with access to the
configured model is required.

Create a `.env` file in the project root containing:

```dotenv
GROQ_API_KEY=your_api_key_here
```

Alternatively, run the experiment without configuring a key beforehand.
The program will prompt for it if `GROQ_API_KEY` is not available.

Do not commit your API key or `.env` file.

### 3. Run the experiments

From the repository root, run:

```bash
python assignment_1/run_experiments.py
```

The script makes six sequential model requests:
two prompting strategies for each of the three paper pairs.

Configuration:
- Provider: Groq
- Model: `openai/gpt-oss-120b`
- Temperature: `0`
- Input: paper titles and abstracts
- Each request is independent, without previous conversation history.

### 4. Inspect the outputs

Responses are saved in `outputs/`, using names such as:

```text
pair1_zero_shot.json
pair1_one_shot.json
```

Valid JSON responses are saved as `.json`. Responses that are not valid
JSON are preserved as `.txt` for inspection. The response text is saved
without modification.

Running the experiments again overwrites files with matching names.
Back up existing outputs first if you want to retain an earlier run.

The committed outputs record the submitted experiment. New runs may
produce different responses even with temperature set to zero.

### 5. Evaluate the results

Compare each response with the corresponding reference in `gold_labels/`:

- Conflict type: whether it matches the reference category.
- Conflicting claim: whether it identifies the actual disagreement.
- Explanation quality: a manual score from 1 (wrong) to 5
  (as good as the reference explanation).

Gold labels use evidence from relevant paper sections, while model inputs
contain abstracts only. Evaluation is manual; running the script generates
responses but does not calculate these scores.

### Project files

- `assignment_1/llm.py`: prompts, API setup, and model-call functions.
- `assignment_1/run_experiments.py`: experiment loop and output saving.
- `data/paper_pairs.json`: input titles and abstracts for all three pairs.
- `gold_labels/`: reference answers and supporting evidence.
- `outputs/`: saved model responses.
- `requirements.txt`: Python dependencies.