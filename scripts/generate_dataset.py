"""
Dataset Generator
Creates a synthetic 10,000+ tweet dataset for sentiment analysis.

Author: Aaditya Hriday
"""

import csv
import os
import random
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

POSITIVE_TEMPLATES = [
    "I love this! {adj} experience overall",
    "Just had the {adj} day ever! Feeling blessed",
    "This product is {adj}! Highly recommend it",
    "So grateful for this {adj} opportunity",
    "Amazing {noun}! Couldn't be happier with the results",
    "Best {noun} I've ever had! Absolutely {adj}",
    "Feeling so {adj} today! Life is good",
    "This is {adj}! Everyone should try this",
    "Just got promoted! Feeling {adj} and thankful",
    "The weather is {adj} today, perfect for a walk",
    "Had a {adj} time with friends today",
    "This movie was absolutely {adj}! Must watch",
    "So proud of my team! They did a {adj} job",
    "The food here is {adj}! Coming back for sure",
    "Just finished a {adj} workout! Feeling energized",
    "Thank you for the {adj} service! Will recommend",
    "My new phone is {adj}! Worth every penny",
    "This book is {adj}! Can't put it down",
    "Just got the best news! Feeling {adj}",
    "This app is {adj}! Makes my life so much easier",
    "Won the competition! So {adj} right now",
    "The concert was {adj}! Best night of my life",
    "Finally achieved my goal! Feeling {adj}",
    "This restaurant is {adj}! The food was perfect",
    "Got accepted into my dream school! So {adj}",
    "The customer support was {adj}! Very helpful team",
    "Just watched the sunset and it was {adj}",
    "My vacation was absolutely {adj}! Best trip ever",
    "The new update is {adj}! Great improvements",
    "Celebrated my birthday with an {adj} party",
]

NEGATIVE_TEMPLATES = [
    "Terrible experience! The {noun} was {adj}",
    "I hate this! The service was {adj}",
    "Worst {noun} ever! Completely {adj}",
    "So disappointed with this {adj} product",
    "This is {adj}! Don't waste your money",
    "Had a {adj} day. Everything went wrong",
    "The quality is {adj}! Expected much better",
    "Can't believe how {adj} this service is",
    "Frustrated with the {adj} customer support",
    "This app keeps crashing! So {adj}",
    "Wasted my money on this {adj} product",
    "The delivery was {adj}! Took way too long",
    "Horrible {noun}! Never coming back again",
    "This is the most {adj} experience I've had",
    "The food was {adj}! Wouldn't recommend",
    "So angry about this {adj} situation",
    "The movie was {adj}! Total waste of time",
    "Broken on arrival! This is {adj}",
    "Terrible {noun}! The worst I've encountered",
    "Had to wait hours! Such {adj} management",
    "This update ruined everything! So {adj}",
    "The hotel was {adj}! Nothing like the pictures",
    "Got scammed! This company is {adj}",
    "My order was wrong again! {adj} service",
    "The wifi keeps disconnecting! So {adj}",
    "This phone has {adj} battery life",
    "Rude staff and {adj} atmosphere",
    "The price is {adj} for what you get",
    "Software is full of bugs! Very {adj}",
    "Lost my data because of this {adj} app",
]

NEUTRAL_TEMPLATES = [
    "Just checked the {noun}. It seems okay",
    "The weather today is {adj}. Nothing special",
    "Had my usual {noun} for lunch today",
    "The new {noun} update is available now",
    "Going to the store to get some {noun}",
    "The meeting is scheduled for tomorrow at 3pm",
    "Just read an article about {noun}",
    "The traffic seems {adj} today",
    "Need to finish my {noun} by Friday",
    "The price of {noun} hasn't changed much",
    "Watching the news about {noun} right now",
    "The report shows {adj} results this quarter",
    "Just downloaded the new {noun} app",
    "The event starts at 6pm. Bring your {noun}",
    "The temperature is {adj} degrees outside",
    "Had a regular {noun} meeting this morning",
    "The store opens at 9am on weekdays",
    "Just received my {noun} in the mail today",
    "The bus was {adj} minutes late today",
    "The conference will cover topics about {noun}",
    "Signed up for the new {noun} service",
    "The exam results will be out next week",
    "Taking a course on {noun} this semester",
    "The project deadline is next Monday",
    "Read the review about the new {noun}",
    "The market was {adj} today overall",
    "Went grocery shopping for weekly {noun}",
    "The podcast episode was about {noun}",
    "Just set up my new {noun} account",
    "The library has new books about {noun}",
]

POS_ADJS = [
    "amazing", "wonderful", "fantastic", "incredible", "awesome", "brilliant",
    "outstanding", "excellent", "superb", "magnificent", "delightful", "perfect",
    "marvelous", "spectacular", "phenomenal", "exceptional", "glorious", "splendid",
    "terrific", "fabulous", "thrilled", "ecstatic", "overjoyed", "grateful",
]

NEG_ADJS = [
    "terrible", "horrible", "awful", "dreadful", "disappointing", "frustrating",
    "pathetic", "atrocious", "abysmal", "miserable", "disgusting", "appalling",
    "annoying", "unacceptable", "ridiculous", "outrageous", "infuriating", "useless",
    "broken", "worst", "poor", "bad", "defective", "unreliable",
]

NEU_ADJS = [
    "regular", "normal", "average", "typical", "moderate", "standard",
    "ordinary", "usual", "common", "fair", "steady", "stable",
    "okay", "fine", "alright", "decent", "reasonable", "expected",
]

NOUNS = [
    "product", "service", "experience", "quality", "delivery", "support",
    "food", "weather", "technology", "software", "hardware", "team",
    "results", "performance", "design", "update", "feature", "interface",
    "supplies", "groceries", "data", "analytics", "coffee", "lunch",
]

EXTRA_POSITIVE = [
    "Absolutely love it!", "This made my day!", "Highly recommended!",
    "Five stars! No doubt!", "Everyone needs this!", "Pure joy!",
    "Exceeded all my expectations!", "Blown away by the quality!",
    "This deserves all the praise!", "Couldn't ask for anything better!",
]

EXTRA_NEGATIVE = [
    "Never again!", "Save your money!", "Total ripoff!",
    "Zero stars if I could!", "Biggest regret!", "Complete disaster!",
    "Stay away from this!", "Waste of time and money!",
    "How is this even legal?", "Absolutely unacceptable!",
]

EXTRA_NEUTRAL = [
    "It is what it is.", "Nothing remarkable.", "Seems standard.",
    "About what you'd expect.", "Neither good nor bad.", "Fairly typical.",
    "Could go either way.", "Time will tell.", "We'll see how it goes.",
    "No strong opinions on this.", "Just another day.", "Business as usual.",
]


def generate_tweet(sentiment: str) -> str:
    """Generate a single synthetic tweet for the given sentiment."""
    if sentiment == "positive":
        template = random.choice(POSITIVE_TEMPLATES)
        adj = random.choice(POS_ADJS)
        extra = random.choice(EXTRA_POSITIVE) if random.random() > 0.6 else ""
    elif sentiment == "negative":
        template = random.choice(NEGATIVE_TEMPLATES)
        adj = random.choice(NEG_ADJS)
        extra = random.choice(EXTRA_NEGATIVE) if random.random() > 0.6 else ""
    else:
        template = random.choice(NEUTRAL_TEMPLATES)
        adj = random.choice(NEU_ADJS)
        extra = random.choice(EXTRA_NEUTRAL) if random.random() > 0.6 else ""

    noun = random.choice(NOUNS)
    tweet = template.format(adj=adj, noun=noun)

    # Add hashtags randomly
    if random.random() > 0.5:
        hashtags = ["#tech", "#life", "#review", "#daily", "#update", "#mood"]
        tweet += " " + random.choice(hashtags)

    # Add mention randomly
    if random.random() > 0.7:
        tweet += f" @user{random.randint(100, 999)}"

    if extra:
        tweet += " " + extra

    return tweet


def generate_dataset(output_path: str, n_samples: int = 12000) -> None:
    """Generate the full synthetic tweet dataset."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    sentiments = ["positive", "negative", "neutral"]
    per_class = n_samples // 3
    remainder = n_samples % 3

    rows = []
    for sentiment in sentiments:
        count = per_class + (1 if sentiments.index(sentiment) < remainder else 0)
        for _ in range(count):
            tweet = generate_tweet(sentiment)
            rows.append({"text": tweet, "sentiment": sentiment})

    random.shuffle(rows)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "sentiment"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Dataset generated: {len(rows)} samples -> {output_path}")
    for s in sentiments:
        c = sum(1 for r in rows if r["sentiment"] == s)
        print(f"  {s}: {c}")


if __name__ == "__main__":
    output = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "raw", "tweets.csv",
    )
    generate_dataset(output, n_samples=12000)
