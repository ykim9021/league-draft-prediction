"""Compare frozen and rolling forecasts on expanding chronological splits of Leaguepedia games."""
import argparse
import json
from collections import Counter
from itertools import combinations, groupby
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score, brier_score_loss

from lol_draft_predictor.model import features as old


def load(path):
    df = pd.DataFrame(json.loads(Path(path).read_text()))
    df["Winner"] = pd.to_numeric(df.Winner, errors="coerce")
    df["DateTime_UTC"] = pd.to_datetime(df.DateTime_UTC, utc=True)
    for side in ("Team1", "Team2"):
        for field in ("Picks", "Bans"):
            key = side + field
            df[key] = df[key].fillna("").map(lambda s: [x.strip() for x in s.split(",") if x.strip()])
        df = df[df[side+"Picks"].map(len) == 5]
    df = df[df.Winner.isin([1, 2])].dropna(subset=["Team1","Team2","GameId","DateTime_UTC"])
    return df.drop_duplicates("GameId").sort_values(["DateTime_UTC","GameId"]).reset_index(drop=True)


def keys(picks, other):
    return (list(enumerate(picks)), list(combinations(sorted(picks), 2)),
            list(zip(picks, other)))


class History:
    def __init__(self):
        self.rating = Counter()
        self.games = Counter()
        self.wins = Counter()
        self.comfort = Counter()

    def side(self, team, picks, other):
        # Centered posterior rates, expressed in percentage points.
        out = [self.rating[team] / 100]
        for kind, group in enumerate(keys(picks, other)):
            rates = [(self.wins[kind,k] - .5*self.games[kind,k]) /
                     (10+self.games[kind,k]) for k in group]
            out.append(100*np.mean(rates))
        out.append(sum(np.log1p(self.comfort[team,i,c]) for i,c in enumerate(picks)))
        return np.array(out)

    def vector(self, row):
        return (self.side(row.Team1, row.Team1Picks, row.Team2Picks) -
                self.side(row.Team2, row.Team2Picks, row.Team1Picks))

    def update(self, batch):
        delta = Counter()
        for r in batch:
            expected = 1/(1+10**((self.rating[r.Team2]-self.rating[r.Team1])/400))
            change = 32*((r.Winner == 1)-expected)
            delta[r.Team1] += change
            delta[r.Team2] -= change
            for team, picks, opp, won in [
                (r.Team1,r.Team1Picks,r.Team2Picks,r.Winner == 1),
                (r.Team2,r.Team2Picks,r.Team1Picks,r.Winner == 2)]:
                for kind, group in enumerate(keys(picks, opp)):
                    for key in group:
                        self.games[kind,key] += 1
                        self.wins[kind,key] += int(won)
                for i,c in enumerate(picks):
                    self.comfort[team,i,c] += 1
        self.rating.update(delta)


def replay(df):
    history, rows = History(), []
    for _, group in groupby(df.itertuples(), key=lambda r:r.DateTime_UTC):
        batch = list(group)
        rows.extend(history.vector(r) for r in batch)
        history.update(batch)
    return np.array(rows), history


def fit(X,y):
    return LogisticRegression(C=.5,max_iter=2000).fit(X,y)


def evaluate(train,test):
    y = (train.Winner == 1).astype(int)
    raw = old.build_raw_stats(train)
    A,_ = old.build_feature_matrix_loo(train,raw)
    B,_ = old.build_feature_matrix_plain(test,old.lookup_tables_from_raw(raw))
    base = LogisticRegression(C=.5,class_weight="balanced",max_iter=2000).fit(A,y)
    X,h = replay(train)
    Z = np.array([h.vector(r) for r in test.itertuples()])
    results = {"team1": np.full(len(test),y.mean()), "original":base.predict_proba(B)[:,1]}
    for name,cols in [("elo", [0]), ("draft", [1,2,3]), ("combined",range(5))]:
        results[name] = fit(X[:,cols],y).predict_proba(Z[:,cols])[:,1]
    return results


def report(label, y, p):
    print(f"{label:18} {accuracy_score(y,p>=.5):.4f} {roc_auc_score(y,p):.4f} "
          f"{log_loss(y,p,labels=[0,1]):.4f} {brier_score_loss(y,p):.4f}")


def benchmark(df):
    if len(df) < 100:
        raise ValueError("Supply at least 100 historical games.")
    bounds = [int(len(df)*p) for p in (.4,.6,.8,1)]
    windows = list(zip(bounds,bounds[1:]))
    if len(df) >= 1000:
        windows.append((len(df)-593,len(df)))
    X,_ = replay(df)
    y = (df.Winner == 1).astype(int)
    for start,end in windows:
        for i in (start,end):
            if i < len(df) and df.DateTime_UTC.iloc[i] == df.DateTime_UTC.iloc[i-1]:
                raise ValueError("Cut falls within a timestamp. Move the split to a batch boundary.")
        print("Training",start,"Test",end-start,"| accuracy AUC logloss Brier")
        for name,p in evaluate(df.iloc[:start],df.iloc[start:end]).items():
            report("fixed:"+name,y[start:end],p)
        for name,cols in [("elo",[0]),("draft",[1,2,3]),("combined",range(5))]:
            clf = fit(X[:start,cols],y[:start])
            p = clf.predict_proba(X[start:end,cols])[:,1]
            report("rolling:"+name,y[start:end],p)


def predict(df, teams, picks):
    if len(set(picks)) != 10 or teams[0] == teams[1]:
        raise ValueError("Use two different teams and ten unique picks.")
    X,history = replay(df)
    clf = fit(X,(df.Winner == 1).astype(int))
    a,b = picks[:5],picks[5:]
    delta = history.side(teams[0],a,b)-history.side(teams[1],b,a)
    for team in teams:
        if team not in history.rating:
            print("Unknown team, using neutral rating:",team)
    print("Team 1 win estimate: {:.1%}".format(clf.predict_proba([delta])[0,1]))
    print("Log-odds contributions (positive favors Team 1)")
    print(f"intercept {clf.intercept_[0]:+.3f}")
    for label,impact in zip(["Elo","role","pairs","matchups","familiarity"],delta*clf.coef_[0]):
        print(f"{label} {impact:+.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot")
    parser.add_argument("--teams",nargs=2)
    parser.add_argument("--picks",nargs=10)
    args = parser.parse_args()
    if bool(args.teams) != bool(args.picks):
        parser.error("Use --teams and --picks together.")
    data = load(args.snapshot)
    if args.teams:
        predict(data,args.teams,args.picks)
    else:
        benchmark(data)
