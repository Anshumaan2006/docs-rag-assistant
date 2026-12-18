from ingest import load_pdfs, chunk_pages
from retrieve import search

# 10 NEW questions, never used while tuning.
# (question, part of the PDF name, keyword that must be in the correct chunk, all lowercase)
TESTS = [
    ("How can I get several scores at once for a model during cross-validation?", "cross-validation", "cross_validate"),
    ("Can I get a prediction for every sample from models that did not see it?", "cross-validation", "cross_val_predict"),
    ("How do I keep samples from the same group out of both training and test sets?", "cross-validation", "groupkfold"),
    ("How do I check if my cross-validation score is better than random chance?", "cross-validation", "permutation"),
    ("How do I stop preprocessing from leaking test information into training?", "cross-validation", "pipeline"),
    ("Can Gaussian processes give me confidence intervals for predictions?", "gaussian", "confidence"),
    ("How are the kernel's settings chosen in a Gaussian process?", "gaussian", "marginal"),
    ("How do I plot a precision-recall curve?", "visualizations", "precisionrecalldisplay"),
    ("How do I show a partial dependence plot?", "visualizations", "partialdependencedisplay"),
    ("How many iterations did the PLSCanonical algorithm actually use?", "pls-canonical", "n_iter_"),
]

all_chunks = chunk_pages(load_pdfs())


def keyword_exists(source, keyword):
    return any(source in c["source"].lower() and keyword in c["text"].lower()
               for c in all_chunks)


hit5 = hit1 = used = 0
for question, source, keyword in TESTS:
    if not keyword_exists(source, keyword):
        print(f"SKIP  keyword '{keyword}' not found in {source}: {question}")
        continue
    used += 1
    results = search(question, k=5)
    flags = [source in meta["source"].lower() and keyword in text.lower()
             for text, meta in results]
    hit5 += any(flags)
    hit1 += flags[0]
    print(("HIT " if any(flags) else "MISS") + ("  top1 " if flags[0] else "       ") + question)

if used:
    print(f"\nQuestions used: {used} of {len(TESTS)}")
    print(f"Top-5 hit rate: {hit5}/{used} = {hit5 / used:.0%}")
    print(f"Top-1 hit rate: {hit1}/{used} = {hit1 / used:.0%}")