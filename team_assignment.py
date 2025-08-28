import cv2
import numpy as np
from sklearn.cluster import KMeans

def extract_dominant_color(frame, bbox, k=2):
    x1,y1,x2,y2 = bbox
    crop = frame[y1:y2, x1:x2]
    data = crop.reshape(-1,3)
    km = KMeans(n_clusters=k, random_state=0).fit(data)
    counts = np.bincount(km.labels_)
    dom = km.cluster_centers_[np.argmax(counts)]
    return tuple(map(int, dom))

def assign_entities(objs, frame):
    """
    Splits into players + ball, then:
     - n==0 -> returns []
     - n==1 -> that player='home'
     - n==2 -> 2-cluster on hue -> home/away
     - n>=3 -> 3-cluster on (H,S) -> home/away/referee
    """
    ball    = [o for o in objs if o['type']=='ball']
    players = [o for o in objs if o['type']=='person']

    n = len(players)
    if n == 0:
        return [], ball

    if n == 1:
        single = players[0]
        single['team'] = 'home'
        return [single], ball

    # extract BGR → HSV features
    colors = [extract_dominant_color(frame, p['bbox']) for p in players]
    hsv    = [cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2HSV)[0][0] for c in colors]

    # 2 players: cluster on Hue only
    if n == 2:
        hues = np.array([[h] for h,s,v in hsv], dtype=float)
        km2  = KMeans(n_clusters=2, random_state=0).fit(hues)
        labels = km2.labels_
        assigned = []
        for p,lbl in zip(players, labels):
            team = 'home' if lbl==0 else 'away'
            assigned.append({**p, 'team': team})
        return assigned, ball

    # 3+ players: cluster on (Hue,Sat) into 3 groups
    features = np.array([[h,s] for h,s,v in hsv], dtype=float)
    km3  = KMeans(n_clusters=3, random_state=0).fit(features)
    labels = km3.labels_

    # identify referee cluster = lowest mean saturation
    sat_means = [features[labels==i,1].mean() for i in range(3)]
    ref_cluster = int(np.argmin(sat_means))

    # the other two: assign home/away by ascending hue mean
    other = [i for i in range(3) if i!=ref_cluster]
    hue_means = [(i, features[labels==i,0].mean()) for i in other]
    hue_means.sort(key=lambda x:x[1])
    home_cluster, away_cluster = hue_means[0][0], hue_means[1][0]

    assigned = []
    for p,lbl in zip(players, labels):
        if lbl == ref_cluster:
            team = 'referee'
        elif lbl == home_cluster:
            team = 'home'
        else:
            team = 'away'
        assigned.append({**p, 'team': team})

    return assigned, ball
