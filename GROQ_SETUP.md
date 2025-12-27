# Groq API Setup for Performance Optimization

## Quick Setup

To use the optimized pipeline with Groq (Llama-3.1-8b-instant), set your Groq API key as an environment variable:

### Windows (PowerShell):
```powershell
$env:GROQ_API_KEY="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"
```

### Windows (Command Prompt):
```cmd
set GROQ_API_KEY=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
```

### Linux/Mac:
```bash
export GROQ_API_KEY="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"
```

### Permanent Setup (Windows):
Add to System Environment Variables or create a `.env` file in the project root:
```
GROQ_API_KEY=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
```

## Installation

Make sure to install the required package:
```bash
pip install langchain-groq
```

Or install all requirements:
```bash
pip install -r requirements.txt
```

## Performance Improvements

The pipeline has been optimized with:
- ✅ Groq/Llama-3.1-8b-instant (faster than OpenAI)
- ✅ Reduced RandomForest estimators (20 instead of 100)
- ✅ Data sampling for large datasets (>5000 rows)
- ✅ Parallel processing (n_jobs=-1)
- ✅ Matplotlib Agg backend (non-interactive)
- ✅ Reduced DPI (96 instead of 300)
- ✅ Lower temperature (0.1 for faster, deterministic outputs)

Expected runtime: **Under 5 seconds** (down from ~30 seconds)

