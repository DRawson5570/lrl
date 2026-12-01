"""Meeting-room problems.

The generator is unchanged from the first LRL scheduling experiment
(scheduling_lrl_paper.py in github.com/DRawson5570/AI-Wisdom-Distillation), so both experiments draw meetings the same way.
"""
import random
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class SchedulingProblem:
    """Time-based scheduling: meetings with time ranges"""
    problem_id: str
    meetings: List[Tuple[int, int]]  # List of (start, end) times
    num_rooms: int
    is_solvable: bool
    max_simultaneous: int  # Peak overlap
    difficulty: str


def generate_problems(num_problems: int = 100, seed: int = 42) -> List[SchedulingProblem]:
    """Generate time-based scheduling problems"""
    random.seed(seed)
    
    problems = []
    problem_id = 0
    
    # Distribution: 33% EASY, 33% MEDIUM, 33% HARD
    difficulties = ["EASY"] * (num_problems // 3) + \
                   ["MEDIUM"] * (num_problems // 3) + \
                   ["HARD"] * (num_problems - 2 * (num_problems // 3))
    random.shuffle(difficulties)
    
    for diff in difficulties:
        if diff == "EASY":
            num_meetings = 2
            num_rooms = random.choice([2, 3])
        elif diff == "MEDIUM":
            num_meetings = random.choice([3, 4])
            num_rooms = random.choice([2, 3])
        else:  # HARD
            num_meetings = random.choice([4, 5, 6])
            num_rooms = random.choice([2, 3, 4])
        
        # Generate meetings with time ranges
        meetings = []
        for _ in range(num_meetings):
            start = random.randint(9, 15)  # 9am to 3pm starts
            duration = random.randint(1, 3)  # 1-3 hours
            end = start + duration
            meetings.append((start, end))
        
        # Calculate max simultaneous meetings
        max_sim = _calculate_max_simultaneous(meetings)
        is_solvable = max_sim <= num_rooms
        
        problems.append(SchedulingProblem(
            problem_id=f"{diff.lower()}_{problem_id}",
            meetings=meetings,
            num_rooms=num_rooms,
            is_solvable=is_solvable,
            max_simultaneous=max_sim,
            difficulty=diff
        ))
        problem_id += 1
    
    return problems


def _calculate_max_simultaneous(meetings: List[Tuple[int, int]]) -> int:
    """Calculate maximum number of meetings happening at the same time"""
    if not meetings:
        return 0
    
    # Create events (start and end)
    events = []
    for start, end in meetings:
        events.append((start, 1))  # Meeting starts
        events.append((end, -1))   # Meeting ends
    
    # Sort events (at same time, process ends before starts)
    events.sort(key=lambda x: (x[0], x[1]))
    
    max_simultaneous = 0
    current = 0
    
    for time, delta in events:
        current += delta
        max_simultaneous = max(max_simultaneous, current)
    
    return max_simultaneous
