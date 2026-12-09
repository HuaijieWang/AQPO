from .matcher import HungarianMatcher
from .match_cost import FocalLossCost, CrossEntropyCost, L1Cost, GIoUCost
from .modified_matcher import HungarianMatcher as ModifedMatcher

def build_matcher(args):
    return HungarianMatcher()
