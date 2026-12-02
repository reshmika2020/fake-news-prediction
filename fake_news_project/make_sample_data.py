"""Creates a small DEMO dataset (data/sample_news.csv) so the app runs immediately.
For real results train on LIAR or ISOT using the Colab notebook."""
import random
import pandas as pd
random.seed(7)
topics = ["the new tax policy", "the city water supply", "the vaccine program", "the election result", "the central bank",
          "the school curriculum", "the highway project", "the energy company", "the border agreement", "the health ministry"]
fake_t = [
    "SHOCKING!!! {t} is a total HOAX and they are hiding the truth from you!",
    "You won't BELIEVE what insiders just exposed about {t}!!! Share before it is deleted!",
    "BREAKING: secret documents prove {t} is a massive cover-up by corrupt elites!",
    "Doctors HATE this: {t} is dangerous and the media is lying to you!!!",
    "Anonymous source reveals {t} was planned to destroy ordinary people. Wake up!",
    "They don't want you to know the terrible truth about {t}. Totally banned story!",
]
real_t = [
    "Officials announced on Tuesday that {t} will be reviewed, according to a statement released by the department.",
    "A report published this week found that {t} had a modest effect, researchers said at a press conference.",
    "The committee met to discuss {t} and agreed to publish its findings next month, a spokesperson told reporters.",
    "Analysts said {t} could affect growth next year, though the data remain preliminary.",
    "Lawmakers debated {t} on Monday; the vote is scheduled for later in the session, local media reported.",
    "According to government figures, {t} was discussed in parliament and a summary was made public.",
]
rows = []
for i in range(400):
    t = random.choice(topics)
    is_fake = i % 2 == 0
    pool = fake_t if is_fake else real_t
    if random.random() < 0.08:          # add some noise/overlap
        pool = real_t if is_fake else fake_t
    rows.append({"text": random.choice(pool).format(t=t), "label": "fake" if is_fake else "real"})
random.shuffle(rows)
pd.DataFrame(rows).to_csv("data/sample_news.csv", index=False)
print("saved", len(rows))
