from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi()
api.authenticate()

print("--- Recent Notebooks by DateRun ---")
nbs = api.kernels_list(competition="enveda-CASMI26-molecule-id-mass-spectra", sort_by="dateRun", page_size=25)
for nb in nbs:
    score = getattr(nb, "best_public_score", None) or getattr(nb, "total_score", None)
    print(f"{nb.ref:65} | votes: {nb.total_votes:3} | score: {score}")

print("\n--- Top Notebooks by Score ---")
nbs_score = api.kernels_list(competition="enveda-CASMI26-molecule-id-mass-spectra", sort_by="scoreDescending", page_size=20)
for nb in nbs_score:
    score = getattr(nb, "best_public_score", None)
    print(f"{nb.ref:65} | votes: {nb.total_votes:3} | score: {score}")

print("\n--- Recent Forum Topics ---")
forum_resp = api.forums_list_topics(search="CASMI")
topics = getattr(forum_resp, "topics", [])
for t in topics[:15]:
    title = getattr(t, "title", "No Title")
    topic_id = getattr(t, "id", None)
    total_msgs = getattr(t, "total_messages", None)
    print(f"[{topic_id}] {title} ({total_msgs} msgs)")
