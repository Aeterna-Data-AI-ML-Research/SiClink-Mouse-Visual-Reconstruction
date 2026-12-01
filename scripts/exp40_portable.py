"""Portable numerical representation of the trained image-pair regression trees."""
import numpy as np
from scripts.exp40_visual_features import pair_features


def export_forest(model,path):
    nodes=[row[0].nodes for row in model._predictors]
    offsets=np.cumsum([0]+[len(n) for n in nodes])
    joined=np.concatenate(nodes)
    assert not joined['is_categorical'].any()
    np.savez_compressed(path,offsets=offsets.astype('i'),feature=joined['feature_idx'].astype('B'),
                        threshold=joined['num_threshold'],left=joined['left'].astype('h'),
                        right=joined['right'].astype('h'),leaf=joined['is_leaf'].astype('B'),
                        value=joined['value'],intercept=model._baseline_prediction.ravel())


def forest_prediction(data,forest):
    # Split rows by each tree's numerical thresholds. No serialized Python objects or
    # specific training-library version are required to evaluate the model.
    data=np.asarray(data,dtype='f')
    out=np.full(len(data),float(forest['intercept'][0]),dtype='d')
    rows=np.arange(len(data))
    feature,threshold=forest['feature'],forest['threshold']
    left,right,leaf,value=(forest[k] for k in ('left','right','leaf','value'))
    for offset in forest['offsets'][:-1]:
        stack=[(int(offset),rows)]
        while stack:
            node,subset=stack.pop()
            if leaf[node]:
                out[subset]+=value[node]
            else:
                choose=data[subset,feature[node]]<=threshold[node]
                if choose.any():
                    stack.append((int(offset)+left[node],subset[choose]))
                if not choose.all():
                    stack.append((int(offset)+right[node],subset[~choose]))
    return out


def pair_utility_matrix(pixels,forest):
    features=pair_features(pixels)
    n=len(pixels)
    matrix=np.empty((n,n),dtype='f')
    for start in range(0,n,32):
        sl=slice(start,start+32)
        data=np.column_stack([a[sl].ravel() for a in features])
        matrix[sl]=forest_prediction(data,forest).reshape(matrix[sl].shape)
    np.fill_diagonal(matrix,100)
    return matrix


def corrected_utility(matrix,correction):
    result=matrix+correction['bi'][:,None]+correction['bj'][None,:]
    result+=np.clip(correction['left']@correction['right'].T,-6,6)
    np.fill_diagonal(result,100)
    return result
