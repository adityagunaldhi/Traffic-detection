# trackers/bytetrack/matching.py
import numpy as np

def iou(b1, b2):
    # b: (x1,y1,x2,y2)
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter_w = max(0, x2-x1)
    inter_h = max(0, y2-y1)
    inter = inter_w * inter_h
    area1 = max(0, (b1[2]-b1[0])*(b1[3]-b1[1]))
    area2 = max(0, (b2[2]-b2[0])*(b2[3]-b2[1]))
    union = area1 + area2 - inter
    return inter/union if union>0 else 0.0

def greedy_match(dets, tracks, iou_thr=0.3):
    """
    dets: list of bbox
    tracks: list of bbox
    returns: matched_pairs, unmatched_dets_idx, unmatched_trks_idx
    greedy by max IOU
    """
    if len(dets)==0 or len(tracks)==0:
        return [], list(range(len(dets))), list(range(len(tracks)))
    iou_mat = np.zeros((len(dets), len(tracks)), dtype=np.float32)
    for i,d in enumerate(dets):
        for j,t in enumerate(tracks):
            iou_mat[i,j] = iou(d, t)
    matched = []
    det_idxs = set(range(len(dets)))
    trk_idxs = set(range(len(tracks)))
    while True:
        idx = iou_mat.argmax()
        r, c = divmod(idx, iou_mat.shape[1])
        if iou_mat[r,c] < iou_thr:
            break
        matched.append((r,c))
        det_idxs.discard(r)
        trk_idxs.discard(c)
        iou_mat[r,:] = -1
        iou_mat[:,c] = -1
    return matched, sorted(list(det_idxs)), sorted(list(trk_idxs))
