
from .base.legged_robot import LeggedRobot

from .morph_dog.morph_dog import MorphDog
from .morph_dog.morph_dog_config_baseline import MorphDogBaseCfg, MorphDogBaseCfgPPO

from .random_dog.random_dog import Randomdog
from .random_dog.random_dog_config_baseline import RandomBaseCfg, RandomBaseCfgPPO

from legged_gym.utils.task_registry import task_registry

task_registry.register( "morph_dog", MorphDog, MorphDogBaseCfg(), MorphDogBaseCfgPPO() )
task_registry.register( "random_dog", Randomdog, RandomBaseCfg(), RandomBaseCfgPPO())