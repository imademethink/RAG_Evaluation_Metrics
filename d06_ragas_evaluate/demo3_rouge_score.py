import asyncio
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import RougeScore

#  https://docs.ragas.io/en/v0.2.2/concepts/metrics/available_metrics/

sample = SingleTurnSample(
    response="The Burj Khalifa Tower is located in India.",
    reference="The Burj Khalifa Tower is located in Dubai."
    # reference="The love is in the air."
)

# The RougeScore score is a set of metrics used to evaluate the quality
# of natural language generations
scorer = RougeScore()
score = asyncio.run(scorer.single_turn_ascore(sample))
print(score)

# Change the rouge_type to rouge1, rouge2 to calculate the ROUGE score
# based on unigrams, bigrams, or longest common subsequence respectively.
scorer2 = RougeScore(rogue_type="rouge1")
# scorer2 = RougeScore(measure_type="recall")
score2 = asyncio.run(scorer2.single_turn_ascore(sample))
print(score2)
