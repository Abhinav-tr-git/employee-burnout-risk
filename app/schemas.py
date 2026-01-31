from pydantic import BaseModel

class EmployeeData(BaseModel):
    monthly_income: float
    job_level: int
    overtime_flag: int
    WorkLifeBalance: int
    job_satisfaction_score: int
    tenure_years: int
    YearsSinceLastPromotion: int



