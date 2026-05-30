
# America Analysis Project

This project analyses how the word 'america' is used in speeches by Barack Obama and Donald Trump.

The goal of the project is to compare which words appear close to 'america' and how strongly they are connected to it using PMI (Pointwise Mutual Information).



## Quick Start
On Mac, use 'python3' instead of 'python'.

Run the analysis with:
python3 america_analysis.py data_obama_only data_trump_only

To run the full project from a fresh setup:

1. Install dependencies:
python3 -m pip install -r requirements.txt

2. Run the analysis:
python3 america_analysis.py data_obama_only data_trump_only

3. Run the tests:
python3 -m pytest test_america_analysis.py



## Requirements
- Python 3.9+
- nltk
- matplotlib
- pytest

### Install dependencies
python3 -m pip install -r requirements.txt

### Install project with pip
The project can also be installed with pip from inside the project folder.

python3 -m pip install .

After installing, the program can also be run with:

america-analysis data_obama_only data_trump_only

### Download required NLTK data
python3 -m nltk.downloader stopwords

If the NLTK stopword corpus is not available, the program uses a small built-in fallback list of common English stopwords so that the analysis can still run.



## What the program does
The program:
- reads speech files from two folders (Obama and Trump).
- cleans and tokenizes the text.
- counts how often the word 'america' appears.
- finds words that appear near 'america'.
- calculates PMI scores for these nearby words.
- saves the results into text files.
- creates simple bar plots for the top 3 nearby words.



## Method

### Context Window
For each occurrence of 'america' the program looks at a fixed number of surrounding words (default: 4 before and after).

### Why PMI?
I use PMI to find words that are especially strongly associated with references to America. This is useful because it does not only show frequent words, but highlights words that occur more often near the target word than expected.

PMI is used to measure how strongly a context word is associated with 'america' compared to how often the word appears in general. This makes it possible to compare not only frequent words, but also words that are especially characteristic of each speaker's use of 'america'.

### Filtering 
- Stopwords (for example: the, and, etc) are removed.
- Names and uninformative words are excluded (for example: trump, obama, united, states).
- Words with very low frequency (< 5) are ignored because rare words can get high PMI scores by chance.

### PMI Formula
PMI measures how strongly two words are associated:

The formula used here:

log2((together_count * total_number_of_words) / (keyword_count * word_count))

Higher PMI means stronger association.



## Results

### Keyword Frequency
- Obama: 623 times
- Trump: 402 times

### Top Nearby Words:
- Obama: remains, largest, immigrants

- Trump: rebuilding, goal, bless

### Example output Obama
- remains: frequency = 5, pmi = 5.8605
- largest: frequency = 6, pmi = 5.7609
- immigrants: frequency = 6, pmi = 5.7214

### Example output Trump
- rebuilding: frequency = 6, pmi = 7.2926
- goal: frequency = 6, pmi = 7.1321
- bless: frequency = 14, pmi = 7.1106

### Example plots
Top 3 nearby words around 'america' based on PMI.

- Trump
![Trump plot](america_analysis_results/trump_top_words_plot.png)

- Obama
![Obama plot](america_analysis_results/obama_top_words_plot.png)

These plots visually show the PMI scores of the most strongly associated words.

### Interpretation
The results show differences in how the word 'america' is used in the speeches of the two speakers.

For Obama, the top nearby words include: 'remains', 'largest', and 'immigrants'.
These words suggest a focus on America's global position, long-term development, and also policy related topics.

For Trump, the top nearby words include: 'rebuilding', 'goal', and 'bless'.
These words indicate a stronger emphasis on action, national identity, and rhetorical or emotional framing.

These interpretations are based on nearby words with the highest PMI scores and show general patterns, not exact conclusions.



## How to run the program

### Run the script
python3 america_analysis.py data_obama_only data_trump_only



## Optional arguments
The program also has optional arguments, which can be changed without editing the code.

### Example: 
python3 america_analysis.py data_obama_only data_trump_only \
--keyword america \
--window 4 \
--top 5 \
--output result_folder

### Arguments
--keyword: sets the word that should be analysed. The default is 'america'.
--window: sets how many words before and after the keyword are checked. The default is '4'.
--top: sets how many top results are saved. The default is '15'.
--output: sets the name of the output folder.



## Running pytest
python3 -m pytest test_america_analysis.py



## Project files
The project folder contains:
- 'america_analysis.py'
- 'test_america_analysis.py'
- 'requirements.txt'
- 'pyproject.toml'
- 'README.md'
- 'data_obama_only/'
- 'data_trump_only/'
- 'america_analysis_results/'

The expected output files are saved in the 'america_analysis_results/' folder:
- 'obama_results.txt'
- 'trump_results.txt'
- 'summary.txt'
- 'obama_top_words_plot.png'
- 'trump_top_words_plot.png'



## Notes
- The program processes files line by line to handle larger datasets efficiently.
- The program only works with .txt files.
- PMI is sensitive to rare words, so the frequency threshold is used to improve reliability.