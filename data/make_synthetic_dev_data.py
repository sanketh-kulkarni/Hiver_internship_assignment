"""
Generates a small SYNTHETIC dataset that mimics the structure of the real
Kaggle "Customer Support on Twitter" dataset (thoughtvector/customer-support-on-twitter).

This exists ONLY so the pipeline can be developed and unit-tested without
network access. It is NOT a substitute for the real dataset and must not be
used for the actual assignment submission — swap it out per README.md.

Real dataset columns (twcs.csv):
    tweet_id, author_id, inbound, created_at, text,
    response_tweet_id, in_response_to_tweet_id
"""

import pandas as pd
import random

random.seed(42)

BRAND = "FakeTelco"  # stand-in brand for offline dev; real run picks a real brand

# A handful of synthetic customer->brand->customer threads covering different
# intents, so downstream code (threading, intent clustering, retrieval) has
# realistic variety to work with even before the real data is loaded.
THREADS = [
    # (customer_msg, brand_reply, customer_followup_or_None)
    ("@FakeTelco my internet has been down since this morning, 3rd time this month!!",
     "@user123 Sorry for the trouble! Can you DM us your account number so we can check the outage in your area?",
     "@FakeTelco just DMed you"),

    ("@FakeTelco why was I charged twice for my bill this month?",
     "@user456 That's not right, let's fix it. Please DM your account details and we'll issue a refund if it's a duplicate charge.",
     None),

    ("@FakeTelco your app keeps crashing every time I try to pay my bill",
     "@user789 Sorry about that! Which phone/OS are you using? We're tracking a crash bug on the payments screen.",
     "@FakeTelco iPhone 14, iOS 17"),

    ("@FakeTelco when is the new 5G plan launching in Mumbai?",
     "@user321 Great question! We're rolling out 5G in Mumbai next month. Keep an eye on our page for the exact date!",
     None),

    ("@FakeTelco I've been on hold for 45 minutes, this is ridiculous",
     "@user654 We're sorry for the wait! Please DM your number and a specialist will call you back within the hour.",
     None),

    ("@FakeTelco can you cancel my subscription? moving abroad",
     "@user987 Sorry to see you go! Please DM your account number and we'll process the cancellation right away.",
     "@FakeTelco done, thanks for the quick help"),

    ("@FakeTelco internet down again in Koramangala area, any ETA?",
     "@user111 We're aware of an outage in that area, our team is on it. Expected fix within 2 hours.",
     None),

    ("@FakeTelco billed for a plan I never signed up for, this is fraud",
     "@user222 We take this seriously. Please DM your account number so we can investigate immediately.",
     "@FakeTelco sent, please resolve asap"),

    ("@FakeTelco your customer care number just hangs up on me every time",
     "@user333 Really sorry about that. DM us your number and a manager will personally call you back today.",
     None),

    ("@FakeTelco can I upgrade my data plan mid-cycle without penalty?",
     "@user444 Yes! You can upgrade anytime and we'll prorate the difference. Want us to do it for you now?",
     "@FakeTelco yes please go ahead"),

    ("@FakeTelco app shows payment failed but money got deducted from my account",
     "@user555 Sorry about that! Please DM your transaction ID, we'll verify and refund within 3-5 business days if needed.",
     None),

    ("@FakeTelco wifi router keeps disconnecting every 10 mins, tried restarting already",
     "@user666 Sounds like a hardware or line issue. Please DM your account number so we can schedule a technician visit.",
     None),

    ("@FakeTelco is there a student discount on the premium plan?",
     "@user777 Yes! Students get 20% off the premium plan with a valid student ID. DM us to apply the discount.",
     None),

    ("@FakeTelco extremely disappointed, been a customer for 10 years and still no resolution on my complaint from last week",
     "@user888 We're very sorry to hear this. Please DM your complaint reference number so we can escalate this immediately.",
     "@FakeTelco reference number is REF-88213"),

    ("@FakeTelco can you tell me the data balance check code?",
     "@user999 Sure! Dial *123# to check your remaining data balance anytime.",
     None),
]


def build_dataframe():
    rows = []
    tweet_id = 1
    for cust_msg, brand_reply, cust_followup in THREADS:
        author_id = f"cust_{tweet_id}"
        # customer inbound tweet
        rows.append({
            "tweet_id": tweet_id,
            "author_id": author_id,
            "inbound": True,
            "created_at": "Wed Jan 01 12:00:00 +0000 2020",
            "text": cust_msg,
            "response_tweet_id": tweet_id + 1,
            "in_response_to_tweet_id": None,
        })
        cust_tweet_id = tweet_id
        tweet_id += 1

        # brand reply
        rows.append({
            "tweet_id": tweet_id,
            "author_id": BRAND,
            "inbound": False,
            "created_at": "Wed Jan 01 12:05:00 +0000 2020",
            "text": brand_reply,
            "response_tweet_id": tweet_id + 1 if cust_followup else None,
            "in_response_to_tweet_id": cust_tweet_id,
        })
        brand_tweet_id = tweet_id
        tweet_id += 1

        if cust_followup:
            rows.append({
                "tweet_id": tweet_id,
                "author_id": author_id,
                "inbound": True,
                "created_at": "Wed Jan 01 12:10:00 +0000 2020",
                "text": cust_followup,
                "response_tweet_id": None,
                "in_response_to_tweet_id": brand_tweet_id,
            })
            tweet_id += 1

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build_dataframe()
    df.to_csv("data/synthetic_twcs_sample.csv", index=False, encoding="utf-8")
    print(f"Wrote {len(df)} synthetic rows to data/synthetic_twcs_sample.csv")
