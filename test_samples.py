from predict import analyze

samples = [
    "My money was deducted two times for the same plan",
    "I cannot log in and my account seems compromised",
    "The parcel is late by a week",
    "My phone caught fire while charging",
    "Where can I see my past invoices",
]

for s in samples:
    r = analyze(s)
    print(f"{s}\n  -> {r['category']} ({r['category_confidence']}) | {r['priority']} ({r['priority_confidence']})\n")