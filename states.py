import os

#1)typred DICT - common approch
from typing import TypedDict

class State(TypeDict):
    topic : str
    summary : str
    score : int

#2)pydantic approach - it is good at data validation
from pydantic import BaseModel,field_validator

class State(BaseModel):
    topic : str
    summary : str
    score : int

    @field_validator('score')
    def score_positive(cls,v):
        if v < 0:
            raise ValueError('score must be positive')


#3)dataclass approach - it is good at data validation
from dataclasses import dataclass,field

@dataclass
class State:
    topic : str
    summary : str
    messages : list = field(default_factory=list)


#4)lnaggraph
from langgraph.graph import MessagesState

class State(MessagesState):
    user_name : str
    languages : str