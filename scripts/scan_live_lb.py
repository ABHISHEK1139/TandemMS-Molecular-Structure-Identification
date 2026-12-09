from kaggle.api.kaggle_api_extended import KaggleApi
import time

api = KaggleApi()
api.authenticate()

page_token = None
rank = 0
found = False

print("Scanning live leaderboard...")
for loop in range(10):  # up to 1000 teams
    try:
        # Note: competition_leaderboard_view prints 'Next Page Token = ...'
        # Let's call the underlying client if needed or use page_size=100
        res = api.competition_leaderboard_view('enveda-CASMI26-molecule-id-mass-spectra', page_size=100, page_token=page_token)
        if not res:
            break
        for idx, t in enumerate(res):
            rank += 1
            if rank <= 5 or rank % 50 == 0:
                print(f"Rank {rank}: {t.team_name} - Score: {t.score}")
            if "ABHISHEK" in t.team_name.upper():
                print(f"\n>>> FOUND OUR TEAM: Rank {rank}: {t.team_name} - Score: {t.score} <<<\n")
                found = True
        # Unfortunately, api.competition_leaderboard_view doesn't return the next token directly in python return value unless we get it from client
        break
    except Exception as e:
        print(f"Error: {e}")
        break
