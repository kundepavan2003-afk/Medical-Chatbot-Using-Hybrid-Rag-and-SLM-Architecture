import pandas as pd

# load disease dataset
disease_df = pd.read_csv(r"D:\Rekha\ML Projects\MedicalChatBot\data\dataset - Sheet1.csv")

# load chatbot training dataset
train_df = pd.read_csv(r"D:\Rekha\ML Projects\MedicalChatBot\data\train_data_chatbot.csv")

print("Disease Dataset:")
print(disease_df.head())

print("\nChatbot QA Dataset:")
print(train_df.head())