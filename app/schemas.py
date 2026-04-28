from pydantic import BaseModel


class PlayerInput(BaseModel):
    age:int
    overall_rating:int
    potential_rating:int
    matches_played:int
    goals:int
    assists:int
    minutes_played:int
    contract_years_left:int
    injury_prone:int


class RecommendationRequest(BaseModel):
    position:str
    budget:float
    max_age:int