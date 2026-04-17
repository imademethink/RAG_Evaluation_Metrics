import asyncio
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._string import NonLLMStringSimilarity, DistanceMeasure
from ragas.metrics import BleuScore

sample = SingleTurnSample(
    response="The Burj Khalifa Tower is located in India.",
    reference="The Burj Khalifa Tower is located in Dubai."
    # reference="The love is in the air."
)

# scorer0 = NonLLMStringSimilarity()
scorer0 = NonLLMStringSimilarity(distance_measure=DistanceMeasure.HAMMING)
score0 = asyncio.run(scorer0.single_turn_ascore(sample))
print(score0)

# The BleuScore score is a metric used to evaluate the quality of response by
# comparing it with reference
scorer = BleuScore()
score = asyncio.run(scorer.single_turn_ascore(sample))
print(score)

# A tuple of float weights for unigrams, bigrams, trigrams
scorer2 = BleuScore(weights=(0.96, 0.01, 0.01, 0.01))
score2 = asyncio.run(scorer2.single_turn_ascore(sample))
print(score2)

