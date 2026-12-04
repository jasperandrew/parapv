# ParaPV Dataset

A dataset of machine-paraphrased phrasal verbs

## Environment

### Conda

```bash
conda env create --file environment.yml
conda activate parapv
python -m parapv --help
```

### Python 3.12 and pip

```bash
python -m pip install -r requirements.txt
python -m parapv --help
```

## APIs

API keys for OpenAI and Jev are required for paraphrase generation and machine annotation, respectively (see `.env.example`).

## Source Data

### PAWS

### Tu & Roth (2012)

### MAGPIE

### ParaAMR

### ParaSCI

### McCarthy (2003)

## Workflow

### 1. Prepare source data

### 2. Annotate sources (PV construction)

### 3. Generate paraphrases

### 4. Annotate results (Meaning retention)

### 5. Run metrics

### 6. Materialize dataset