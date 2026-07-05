from rag_utils import retrieve_disease_info

query = "Fever"

results = retrieve_disease_info(query)

print("\nRetrieved medical information:\n")

for r in results:
    print("-", r)