import pytest

from america_analysis import count_keyword, clean_and_tokenize_line, calculate_pmi, get_words_around_keyword, get_top_results 

def test_count_keyword_basics():

# This checks the normal case where the keyword appears more than once.
# I use a small list so its easy to see the expected result.
    tokens = ["america", "is", "america", "great"]

    assert count_keyword(tokens, "america") == 2



def test_count_keyword_not_found():

# This test checks what happens when the keyword is not on the token list.
# This function should not give an error just simply return 0.
    tokens = ["hello", "world"]

    assert count_keyword(tokens, "america") == 0



def test_clean_and_tokenize_line():

# This test checks whether the cleaning function lowercases the text 
# and removes punctuation and numbers.

    line = "America is so GREAT !!!11122"

    tokens = clean_and_tokenize_line(line)

    # Should be lowercase and only words.
    assert tokens == ["america", "is", "so", "great"]



def test_calculate_pmi_empty_keyword():

# This test checks the case where the keyword does not occur in the corpus
# PMI cannot be calculated without the keyword, so the function should return
# an empty dictionary without crashing.

    tokens = ["hello", "world"]
    nearby_words = ["hello"]

    # The Keyword does not exist, so the result should be empty.
    result = calculate_pmi(tokens, nearby_words, "america")
    assert result == {}



def test_calculate_pmi_basic():

# This test checks a simple PMI case where one word appears near the keyword.
# I am not testing the exact PMI number here.
# The test is mainly about checking that the function creates a result 
# for a valid nearby word.
    tokens = ["america", "is", "strong", "america", "strong"]
    nearby_words = ["strong", "strong"]

    result = calculate_pmi(tokens, nearby_words, "america")

    # Not checking the exact value, just checking if "strong" is in results
    assert "strong" in result



def test_get_words_around_keyword_basic():

# This test checks the normal case where the keyword is in the middle
# of the sentence and has words before and after it.

    tokens = ["we", "love", "america", "and", "freedom"]
    result = get_words_around_keyword(tokens, "america", 2)

    # "love" and "freedom" are within the window and should be included.
    assert "love" in result
    assert "freedom" in result

    # The keyword itself should not be counted as a nearby word.
    assert "america" not in result

    # "and" is an english stopword, so it should be removed.
    assert "and" not in result



def test_get_words_around_keyword_at_start():

# This test checks an edge case where the keyword appears at the beginning
# of the token list.
# Its important to show that even if there are no words before the keyword, 
# the function should still work correctly.

    tokens = ["america", "is", "strong"]
    result = get_words_around_keyword(tokens, "america", 2)

    # "strong" is close to the keyword and not a stopword, so it should appear.
    assert "strong" in result

    # The keyword itself should still be excluded from the list.
    assert "america" not in result



def test_get_top_results_removes_rare_words():

# This test checks whether very rare nearby words get filtered out.
# In this project, I remove words with frequency under 5,
# because rare words can get high PMI scores by accident and make
# the results less reliable.

    tokens = (
        ["america", "strong", "america", "strong", "america", 
         "strong", "america", "strong", "america", "strong"]
         + ["rare"]
    )

    result = get_top_results(tokens, "america", 1, 5)

    # I only need the word part of each result tuple.
    words = [word for word, frequency, pmi in result]

    # "strong" appears often enough near america,
    # so it should stay in the results.
    assert "strong" in words

    # "rare" only appears once, so it should be removed by the 
    # frequency threshold.
    assert "rare" not in words



def test_get_top_results_no_keyword():

# This test checks what happens when the keyword does not appear at all.
# The program should not crash, just simply return an empty list.

    tokens = ["hello", "world", "strong"]
    result = get_top_results(tokens, "america", 2, 5)

    # Since there is no "america" in the tokens, it should just return an empty list
    assert result == []
