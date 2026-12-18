import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocess import clean_text

KB = {
    "Billing": [
        "Check your billing history and confirm duplicate charges; we will reverse any double payment within 3-5 working days.",
        "Report unauthorized transactions to your bank and freeze your card; our fraud team will investigate your account.",
        "Download invoices from Account > Billing > Invoices, or request a corrected invoice.",
        "Update your billing address under Account > Billing details.",
    ],
    "Technical Issue": [
        "Clear the app cache, update to the latest version, and restart your device.",
        "Check our status page for outages; if the service is down the engineering team is already working on it.",
        "Try a different browser or disable extensions if pages load slowly or exports fail.",
        "Open Settings > Preferences to change display and notification options.",
    ],
    "Delivery": [
        "Track your parcel with the tracking ID; if it shows delivered but is missing, we will open an investigation with the courier.",
        "Contact the courier to re-deliver or correct the address, or request a reshipment.",
        "Reschedule delivery from Orders > Manage delivery.",
    ],
    "Account Access": [
        "Use Forgot Password and check your spam folder; if no email arrives, verify your registered address.",
        "If you suspect a hack, reset your password, enable two factor authentication, and contact security for an account lock.",
        "Re-sync your authenticator app time or use backup codes for two factor login problems.",
        "Edit your username and profile under Account > Profile.",
    ],
    "Product Quality": [
        "Stop using the product immediately if it is unsafe; we will arrange a free replacement or pickup.",
        "Submit photos of the defect and your order ID to start a warranty replacement.",
        "Minor cosmetic issues can be reported for a partial credit or goodwill discount.",
    ],
    "Refund": [
        "Refunds take 5-10 working days to reach your bank; share your refund reference if it is delayed.",
        "Start a return from Orders > Return item and print the prepaid label.",
        "We will verify partial refunds against your order and credit any difference.",
    ],
}

_category_model = joblib.load("category_model.pkl")
_priority_model = joblib.load("priority_model.pkl")

# one vectorizer fitted on all KB solutions for similarity ranking
_all = [(c, s) for c, sols in KB.items() for s in sols]
_vec = TfidfVectorizer(stop_words="english").fit([s for _, s in _all])


def recommend(clean, category, top_n=2):
    sols = KB[category]
    sims = cosine_similarity(_vec.transform([clean]), _vec.transform(sols))[0]
    ranked = sorted(zip(sims, sols), reverse=True)
    return [s for _, s in ranked[:top_n]]


def analyze(text: str) -> dict:
    clean = clean_text(text)
    cat = _category_model.predict([clean])[0]
    cat_conf = _category_model.predict_proba([clean]).max()
    pri = _priority_model.predict([clean])[0]
    pri_conf = _priority_model.predict_proba([clean]).max()
    return {
        "category": cat,
        "category_confidence": round(float(cat_conf), 2),
        "priority": pri,
        "priority_confidence": round(float(pri_conf), 2),
        "recommended_solutions": recommend(clean, cat),
    }


if __name__ == "__main__":
    print("Type a complaint (or 'quit'):")
    while True:
        t = input("> ")
        if t.strip().lower() in {"quit", "exit"}:
            break
        r = analyze(t)
        print(f"Category : {r['category']} ({r['category_confidence']})")
        print(f"Priority : {r['priority']} ({r['priority_confidence']})")
        for i, s in enumerate(r["recommended_solutions"], 1):
            print(f"Solution {i}: {s}")
        print()