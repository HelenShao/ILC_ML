import optuna

# Replace this with the path to your SQLite database (if you're using SQLite storage)
storage = "sqlite:///./database.db"

# Fetch all study summaries
studies = optuna.study.get_all_study_summaries(storage=storage)

# Print the names of all studies
print("Available studies:")
for study in studies:
    print(study.study_name)
    #print(study.best_params)
