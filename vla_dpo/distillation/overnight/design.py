"""The exact 14 command combinations used by the recorded English-BC design."""
TASK = "Pick up the chocolate pudding and place it in the basket"
PHASES = ("approach", "grasp", "early_lift", "carry", "placement", "uniform")
SH = ((1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1))
FLIPS = (("speed", 0, 2), ("speed", 1, 3), ("height", 0, 1), ("height", 2, 3), ("acceleration", 5, 4), ("acceleration", 7, 6))

def conditions(context):
    s, _, h = SH[context]
    return (*SH, (0, -1, 0), (0, 1, 0), (s, -1, h), (s, 1, h))


def key(command):
    return ",".join(map(str, command))
