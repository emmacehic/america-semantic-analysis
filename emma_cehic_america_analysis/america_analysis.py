import re
import math
import argparse
from pathlib import Path
from collections import Counter

import nltk
from nltk.corpus import stopwords

import matplotlib.pyplot as plt

# These words are removed from the nearby words list, because they are either names
# of the speaker or synonyms of the word america, and since I don't want them to
# dominate the results, and they are not very interesting for the comparison, I removed them.

# I chose this manual list, because i noticed in my first results, that these words biased my data,
# they just appeared often near america, but didn't tell me anything new about the
# speakers language use.
words_to_remove = ["barack", "obama", "donald", "trump", "united", "states"]

def get_files_from_folder(folder_name: str) -> list[Path]:
    """
    Finding all text files in a given folder.

    This function checks if the folder exists first. If it doesn't exist the program
    will stop and show a clear error message. After that it will collect all files
    ending with '.txt'.

    Parameters: 
    - folder_name: The name or path of the folder that contains the speech text files.

    Returns: 
    - A list of Path objects, where each Path points to one '.txt' file.

    Raises:
   - FileNotFoundError: If the folder is not existing.
   - ValueError: If the folder is existing but doesn't contain any '.txt' files.

    """

    folder = Path(folder_name)

    # Already checking the folder here, because otherwise the error later would be less clear.
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_name}")
    
    # Finding every file in this folder ending with .txt.
    files = list(folder.glob("*.txt"))

    if len(files) == 0:
        raise ValueError(f"No .txt files found in {folder_name}")
    
    return files

def clean_and_tokenize_line(line: str) -> list[str]:

    """
    Cleaning and tokenizing one line of text.

    First the line is changed to lowercase, so that when we have words like 'America' and 'america'
    they still get counted as the same word. The function then extracts alphabetic words
    and removes punctuation, numbers, and mixed tokens

    Parameters:
    - line: One line of text from a speech file.

    Returns:
    - A list of cleaned word tokens.
    
    """

    line = line.lower()

    # Finding all alphabetic word tokens and remove punctuation, numbers, and symbols.
    # This avoids using a NLTK tokenizer, because it caused problems.
    tokens = re.findall(r"[a-z]+", line)

    # Returning the cleaned list of words.
    return tokens


def get_tokens_from_folder(folder_name: str) -> list[str]:
    
    """
    Reading all text files in a folder and collecting their cleaned tokens.

    This function is going through every '.txt' file in the folder. Each file is then being
    processed line by line, instead of reading the whole document, so that this program
    is also safer for larger text collections.

    Parameters:
    - folder_name: The folder containing all the speech text files.

    Returns:
    - One large list that contains all cleaned tokens from all files.
    
    """

    all_tokens = []
    files = get_files_from_folder(folder_name)

    for file_path in files:

        # Using UTF-8 encoding because speeches may contain special characters.
        with file_path.open("r", encoding="utf-8") as file:
            for line in file:

                # Reading the file line by line instead of file.read,
                # because it is better when working with bigger corpora.
                line_tokens = clean_and_tokenize_line(line)
                all_tokens.extend(line_tokens)

    return all_tokens



def count_keyword(tokens: list[str], keyword: str) -> int:
    """
    Counting how many times the keyword appears in a list of tokens.

    Parameters:
    - tokens: The cleaned token list.

    Returns:
    - The number of times the keyword is occuring in the token list.
    
    """

    count = 0

    # Using a simple loop here, because it makes the counting process very clear.
    # It could have been shorter with Counter, but the explicit loop makes
    # the counting logic easier to follow.
    for token in tokens:
        if token == keyword:
            count += 1

    return count



def get_words_around_keyword(tokens: list[str], keyword: str, window_size: int) -> list[str]:

    """
    Collecting words that appear close to a keyword.

    For every occurrence of the keyword, this function is looking at a fixed window size,
    which means a fixed number of words before and after it. 

    Stopwords, like for example: 'the' or 'and', are being removed, because they are
    very common but not very meaningful. The keyword itself as well as the manually selected
    'words_to_remove' are also being removed.

    Parameters:
    - tokens: The cleaned token list.
    - keyword: The target word, in our case 'america'.
    - window_size: How many words before and after the keyword should be used.

    Returns:
    - A list of nearby content words.
    
    """

    # I use NLTK stopwords to remove very common words like "the", "and", etc.
    # I noticed during testing that NLTK sometimes raises a LookUpError
    # if the stopword list has not been downloaded yet.
    # In that case, the code uses a small fallback list of
    # common English stopwords, so the program can still run.

    try: 
        # Trying to load the English stopwords from NLTK.
        stop_words = set(stopwords.words("english"))
    
    except LookupError: 

        # Fallback stopword list used when the NLTK stopword corpus is not available.
        stop_words = {
            "the", "and", "is", "in", "to", "of", "a", "for", "on", "with",
            "as", "by", "that", "this", "it", "we", "our", "are", "be",
            "from", "at", "an", "or", "but", "not", "have", "has", "had"
        }
    
    nearby_words = []

    for i in range(len(tokens)):
        if tokens[i] == keyword:
            start = i - window_size
            end = i + window_size + 1


            # Avoiding negative indexes at the beginning of the token list.
            # This is important because the keyword could appear near the start of the text.
            if start < 0:
                start = 0

            # Avoiding going past the end of the token list.
            if end > len(tokens):
                end = len(tokens)

            for j in range(start, end):
                if j != i:
                    word = tokens[j]

                    # Removing words that are not useful for the analysis.
                    # Removing the keyword itself too, because otherwise the result would just
                    # tell me that 'america' appears near 'america', and this is not useful at all.
                    if word != keyword and word not in stop_words and word not in words_to_remove:
                        nearby_words.append(word)

    return nearby_words



def calculate_pmi(tokens: list[str], nearby_words: list[str], keyword: str) -> dict[str, float]:
    """
    Calculating PMI scores for the words that appear near the keyword.

    I am using PMI (Pointwise Mutual Information) in this project to estimate how 
    strongly a nearby word is associated with the keyword. A higher PMI means that
    the  word appears near the keyword more often than expected from its 
    general frequency in the whole corpus.

    The used formula here:
    log2((together_count * total_number_of_words) / (keyword_count * word_count))

    Parameters:
    - tokens: All cleaned tokens from one speaker's speeches.
    - nearby words: Words collected from the keyword windows.
    - keyword: The target word thats being analysed. In our case: 'america'.

    Returns:
    - A dictionary where each key is a nearby word and each value is its PMI score. 
    The PMI score is rounded to 4 decimals.

    """

    # Using counter here because it avoids writing extra loops just for counting.
    token_counts = Counter(tokens)
    nearby_counts = Counter(nearby_words)

    total_number_of_words = len(tokens)
    keyword_count = token_counts[keyword]

    pmi_scores = {}

    # If the keyword is not in the corpus, then the PMI cannot be calculated.
    # Returning an empty dictionary is safer than letting the program crash.
    if keyword_count == 0:
        return pmi_scores
    
    # Only looping over nearby_words, because I only need the PMI for the words that occur near the keyword.
    for word in nearby_words:
        word_count = token_counts[word]
        together_count = nearby_counts[word]

        # This check avoids division by zero
        # and only calculates PMI for meaningful cases.
        if word_count > 0 and together_count > 0:
            score = math.log2((together_count * total_number_of_words) / (keyword_count * word_count))
            pmi_scores[word] = round(score, 4)

    return pmi_scores



def get_top_results(tokens: list[str], keyword: str, window_size: int, top_number: int) -> list[tuple[str, int, float]]:
    
    """
    Getting the most important nearby words for one speaker.

    This function is combining the main analysis steps. 
    First its collecting the words around the keyword, then how many times each
    nearby word appears, and then it calculates the PMI scores for them. Very rare words are being
    removed, because a word that is appearing only once or twice can get a high PMI by accident.

    Parameters:
    - tokens: The cleaned tokens from one speaker.
    - keyword: The word that is being analysed.
    - window_size: The number of words before and after the keyword.
    - top_number: The maximum number of results to return.

    Returns:
    - A list of tuples that are sorted in this format: (word, frequency, pmi)

    The list itself is sorted by PMI first, then frequency and then alphabetically.
    
    """

    nearby_words = get_words_around_keyword(tokens, keyword, window_size)

    # Using Counter again here, because I need the frequency of each nearby word.
    freq_counts = Counter(nearby_words)
    pmi_scores = calculate_pmi(tokens, nearby_words, keyword)

    results = []

    for word in freq_counts:
        frequency = freq_counts[word]
        pmi = pmi_scores.get(word, 0)
        
        # I removed words with the frequency under 5 to avoid unstable results.
        # This threshold is a bit arbitrary, but it helps removing random rare words.
        # Without it a word that appears only once could look more important than it really is.
        if frequency < 5:
            continue

        results.append((word, frequency, pmi))

    # Sorting by the highest PMI, then highest frequency and then alphabetically.
    # Using negative signs, because I want PMI and frequency in descending order.
    results.sort(key= lambda item: (-item[2], -item[1], item[0]))

    return results[:top_number]


def save_results(count: int, results: list[tuple[str, int, float]], speaker_name: str, keyword: str, file_name: Path) -> None:

    """
    Saving the results for one speaker to a text file.

    The file is containing the total number of times the keyword appears and
    then a list of nearby words with their frequency and PMI score.

    Parameters:
    - count: How many times the keyword appears.
    - results: The nearby word results for the speaker.
    - speaker_name: The name of the speaker. In our case: 'Obama' or 'Trump'.
    - keyword: The word being analysed.
    - file_name: The output file path.

    Returns:
    - None. This function writes the results directly into a file.
    
    """

    with file_name.open("w", encoding="utf-8") as file:
        
        # Writing the output in a simple text format, because its the easiest to read and no table library is needed.
        file.write(f"Analysis of the word '{keyword}' in {speaker_name} speeches\n")
        file.write("==========================================================\n\n")

        file.write(f"The word '{keyword}' appears {count} times\n\n") 

        file.write(f"Top nearby words in {speaker_name} speeches:\n\n")

        for word, frequency, pmi in results:

            # Each line is containing the word, its frequency and its PMI score,
            # so that it can be compared how often it appears and how strongly it is connected.
            file.write(f"- {word}: frequency = {frequency}, pmi = {pmi}\n")


def save_summary(obama_count: int, trump_count: int, obama_results: list[tuple[str, int, float]], trump_results: list[tuple[str, int, float]], keyword: str, file_name: Path) -> None:
   
    """
    Saving a combined summary file for both of the speakers.

    This file is useful because it puts the Obama and Trump results into one place. 
    This can make the interpretation of the results easier.
    It includes the keyword counts and the top nearby words for both speakers.

    Parameters:
    - obama_count:
    - trump_count:
    - obama_result:
    - trump_result:
    - keyword:
    - file_name:

    Returns:
    - None. This function writes the summary directly to a file.
    
    """

    with open(file_name, "w", encoding= "utf-8") as file:

        file.write(f"Analysis of the word '{keyword}' in Obama and Trump speeches\n")
        file.write("===========================================================\n\n")

        file.write("Keyword counts:\n\n")
        file.write(f"Obama: '{keyword}' appears {obama_count} times\n")
        file.write(f"Trump: '{keyword}' appears {trump_count} times\n\n")

        file.write("Top nearby words in Obama speeches:\n\n")
        for word, frequency, pmi in obama_results:
            file.write(f"- {word}: frequency = {frequency}, pmi = {pmi}\n")

        file.write("\nTop nearby words in Trump speeches:\n\n")
        for word, frequency, pmi in trump_results:
            file.write(f"- {word}: frequency = {frequency}, pmi = {pmi}\n")


def save_obama_plot(obama_results: list[tuple[str, int, float]], file_name: Path) -> None:
    
    """
    Saving a plot for Obama's top three nearby words.
    This plot is using the first three results from the sorted obama result list.
    Since the results were already sorted in 'get_top_results', these are the
    three highest ranked nearby words according to the sorting method.
    
    Parameters:
    - obama_results: Nearby word results for Obama's speeches.
    - file_name: The path where the plot image should be saved.

    Returns:
    - None. This function saves the plot as an image file.

    """

    # I only used the top three words, because the plot should stay simple and readable.
    # If I plotted to many words, the labels would have become harder to compare.
    top_words = obama_results[:3]

    words = []
    pmi_scores = []

    for word, freq, pmi in top_words:
        words.append(word)
        pmi_scores.append(pmi)

  
    # Making a simple bar chart which is showing the PMI scores for the top words.
    # The plot focuses on PMI instead of frequency, because I want to show association strength.
    plt.bar(words, pmi_scores)
    plt.title("Obama: Top 3 nearby words around 'america'")
    plt.xlabel("Nearby words")
    plt.ylabel("PMI score")

    plt.savefig(file_name)
    plt.close()

def save_trump_plot(trump_results: list[tuple[str, int, float]], file_name: Path) -> None:
    
    """
    Saving a plot for Trump's top three nearby words.

    This function is working the same way as the Obama plot function. The only 
    difference is, that it uses Trump's results.
    Keeping the two plot functions separate made the code easier to read for me.

    Parameters:
    - trump_results: Nearby word results for the Trump speeches.
    - file_name: The path where the plot image should be saved.

    Returns:
    - None. This function saves the plot as an image file.

    """

    top_words = trump_results[:3]

    words = []
    pmi_scores = []

    for word, freq, pmi in top_words:
        words.append(word)
        pmi_scores.append(pmi)

  
    # Making a simple bar chart showing the PMI scores for the top words.
    # Again keeping the plot style simple because the main point is the comparison not the design.
    plt.bar(words, pmi_scores)
    plt.title("Trump: Top 3 nearby words around 'america'")
    plt.xlabel("Nearby words")
    plt.ylabel("PMI score")

    plt.savefig(file_name)
    plt.close()


        

def main() -> None:
    
    """
    Running the full command line program. It takes the command line inputs, then
    reads and cleans the speech files, counts how often the keyword appears, finds
    the words around it, calculates the PMI scores and then saves all the results and plots.

    This program compares two folders:
    one folder with Obama speeches and one folder with Trump speeches.

    """
   
    # Using argparse, because it makes the program more flexible and the settings can be changed
    # from the command line instead of editing the python file.
    parser = argparse.ArgumentParser(description= "Compare the word 'america' in Obama and Trump speeches.")


    # Required input folders.
    parser.add_argument("obama_folder", help= "Folder with Obama speech files.")

    parser.add_argument("trump_folder", help= "Folder with Trump speech files.")


    # Optional settings, which can be adjusted, without having to change the whole program.
    parser.add_argument("--keyword", default= "america", help="Word to analyse.")

    parser.add_argument("--window", type= int, default=4, help= "How many words before and after.")

    parser.add_argument("--top", type= int, default=15, help= "How many top words to save")

    parser.add_argument("--output", default="america_analysis_results", help= "Output folder name.")

    args = parser.parse_args()

    # The window must at least be 1, otherwise there are no surrounding words.
    if args.window < 1:
        raise ValueError("Window must be at least 1.")
    
    # The program should save at least one result.
    # A top value below 1 would not make sense because there is nothing to show.
    if args.top < 1: 
        raise ValueError("Top number must be at least 1.")
    
    output_folder = Path(args.output)

    # Creating the output folder if it does not already exist.
    # Avoiding an error later when the program tries to save files.
    output_folder.mkdir(exist_ok = True)

    #Lowercase the keyword so that it matches the cleaned lowercase tokens.
    keyword = args.keyword.lower()

    # Reading and cleaning the speeches from both speakers.
    # Keeping both separate because I want to compare the results later.
    obama_tokens = get_tokens_from_folder(args.obama_folder)
    trump_tokens = get_tokens_from_folder(args.trump_folder)

    # Counting how often the keyword appears in each speaker's speeches.
    obama_count = count_keyword(obama_tokens, keyword)
    trump_count = count_keyword(trump_tokens, keyword)

    # Getting the strongest nearby words for each speaker.
    # Main analysis step where frequency and PMI are brought together.
    obama_results = get_top_results(obama_tokens, keyword, args.window, args.top)
    trump_results = get_top_results(trump_tokens, keyword, args.window, args.top)

   
    # Saving the separate result file for Obama.
    save_results(
        obama_count,
        obama_results,
        "Obama",
        keyword,
        output_folder / "obama_results.txt"
    )

    # Saving the separate result file for Trump.
    save_results(
        trump_count,
        trump_results,
        "Trump",
        keyword,
        output_folder / "trump_results.txt"
    )

    # Saving one combined summary file.
    save_summary(
        obama_count,
        trump_count,
        obama_results,
        trump_results,
        keyword,
        output_folder / "summary.txt"
    )

    # Saving the plots for the top three nearby words.
    # First for Obama then for Trump.
    # Quick visual versions of the text results.
    save_obama_plot(
        obama_results,
        output_folder / "obama_top_words_plot.png"
    )

    save_trump_plot(
        trump_results,
        output_folder / "trump_top_words_plot.png"
    )


    print("Done. Your results are in the folder:", output_folder)


if __name__ == "__main__":
    main()