# Hindi News Summarizer

This project is a Hindi News Summarizer built using the mT5 model fine-tuned on the `ganeshjcs/hindi-article-summarization` dataset. It features a simple Gradio web interface for automatic summarization of Hindi articles.

## Project Structure
- `app/app.py`: The main Gradio application script, loading the hosted model `Aditya1808/hindi-news-summarizer` from Hugging Face.
- `src/`: Contains source code for data exploration, preprocessing, and training the seq2seq model.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/AdityaChopra18/hindi-news-summarizer.git
   cd hindi-news-summarizer
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   
   pip install -r requirements.txt
   ```

## Usage

### Web Interface
To run the Gradio user interface:
```bash
python app/app.py
```
This will start a local server. Open the provided link in your browser to test the summarizer.

### Model Training
To retrain or fine-tune the model, use the scripts inside the `src` folder:
```bash
python src/train.py
```
This script loads the dataset, tokenizes the text, and trains the mT5 model, saving the checkpoints to the `models/` directory.
