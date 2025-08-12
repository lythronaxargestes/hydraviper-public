from enum import Enum

class ObsEnum(str, Enum):
    PHASE = "phase"
    PHASE_ONEHOT = "phase_onehot"
    IN_DENSITY = "density"
    OUT_DENSITY = "out_density"
    QUEUE = "queue"
    QUEUE_PHASE = "queue_phase"
    PRESSURE = "pressure"
    WAIT_TIME = "wait_time"
    SPEED = "speed"
    MWAQ = "mwaq"
    MIN_GREEN = "min_green"

class ObsSharing(str, Enum):
    SELF = "self"
    NEIGHBOUR = "neighbour"
    ALL = "all"

class RewEnum(str, Enum):
    VOLUME = "volume"
    QUEUE = "queue"
    PRESSURE = "pressure"
    WAIT_TIME = "wait_time"
    WAIT_TIME_VEH = "wait_time_veh"
    SPEED = "speed"
    SPEED_VEH = "speed_veh"
    MWAQ = "mwaq"
    TTC = "ttc"
    PET = "pet"

class RewOps(str, Enum):
    SUM = "sum"
    MIN = "min"
    P10 = "p10"
    MEAN = "mean"
    MEDIAN = "median"
    P90 = "p90"
    MAX = "max"

class LightState(Enum):
    GREEN = "g"
    YELLOW = "y"
    RED = "r"

    @classmethod
    def get_next_state(cls, state):
        state_dict = {
            cls.GREEN: cls.YELLOW,
            cls.YELLOW: cls.RED,
            cls.RED: cls.GREEN
        }
        return state_dict[state]
