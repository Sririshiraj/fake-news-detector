import pandas as pd

fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")

fake["label"] = "FAKE"
true["label"] = "REAL"

fake["content"] = fake["title"] + " " + fake["text"]
true["content"] = true["title"] + " " + true["text"]

data = pd.concat([fake, true])

data = data[["content", "label"]]

data.to_csv("data/combined_news.csv", index=False)

print("Dataset created successfully")