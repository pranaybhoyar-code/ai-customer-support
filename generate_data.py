import random
import pandas as pd

random.seed(42)

TEMPLATES = {
    "Billing": [
        ("I was charged twice for my subscription this month", "High"),
        ("Unauthorized transaction on my card, this looks like fraud", "High"),
        ("My invoice shows an incorrect amount", "Medium"),
        ("The discount code was not applied to my bill", "Medium"),
        ("Can you send me a copy of last month's invoice", "Low"),
        ("I want to update the billing address on my account", "Low"),
    ],
    "Technical Issue": [
        ("The app crashes every time I open it and I cannot work", "High"),
        ("The whole service is down and customers are affected", "High"),
        ("The page loads very slowly on my laptop", "Medium"),
        ("The export button gives an error message", "Medium"),
        ("How do I change the dark mode setting", "Low"),
        ("The notification sound is a bit too quiet", "Low"),
    ],
    "Delivery": [
        ("My order has not arrived and it was a medical supply needed urgently", "High"),
        ("Package shows delivered but I never received it", "High"),
        ("My parcel is delayed by three days", "Medium"),
        ("The courier left my package at the wrong address", "Medium"),
        ("Can I change the delivery time slot for next week", "Low"),
        ("What is the tracking link for my shipment", "Low"),
    ],
    "Account Access": [
        ("I am locked out of my account and cannot access my data", "High"),
        ("Someone hacked my account and changed my password", "High"),
        ("The password reset email is not arriving", "Medium"),
        ("Two factor code is not working on my phone", "Medium"),
        ("How do I change my username", "Low"),
        ("I want to update my profile picture", "Low"),
    ],
    "Product Quality": [
        ("The device overheated and started smoking", "High"),
        ("The product arrived broken and unsafe to use", "High"),
        ("The item stopped working after two weeks", "Medium"),
        ("The colour is different from the website photos", "Medium"),
        ("The packaging was slightly scratched", "Low"),
        ("The manual is missing a few pages", "Low"),
    ],
    "Refund": [
        ("I have been waiting for my refund for two months and need it immediately", "High"),
        ("Refund was promised but the money never came back", "High"),
        ("My refund is only partially credited", "Medium"),
        ("How long does a refund usually take", "Low"),
        ("I want to return an item I bought last week", "Medium"),
        ("Please confirm that my refund request was received", "Low"),
    ],
}

PREFIX = ["Hello,", "Hi team,", "", "To whom it may concern,", "Dear support,"]
SUFFIX = ["Please help.", "Thanks.", "", "Waiting for your reply.", "Kindly look into it."]
URGENT = ["This is urgent.", "Need a fix immediately!", "Very frustrated.", ""]

rows = []
for category, items in TEMPLATES.items():
    for text, priority in items:
        for _ in range(25):
            extra = random.choice(URGENT) if priority == "High" else ""
            full = f"{random.choice(PREFIX)} {text}. {extra} {random.choice(SUFFIX)}"
            rows.append((" ".join(full.split()), category, priority))

df = pd.DataFrame(rows, columns=["text", "category", "priority"]).sample(frac=1, random_state=1)
df.to_csv("complaints.csv", index=False)
print(df.shape)
print(df.head())