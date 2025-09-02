import sqlite3
import pandas as pd
from typing import Dict, List, Tuple, Optional
import argparse

# Connect to the NFL database
conn = sqlite3.connect('nfl_datastore.db')

class FantasyDraftAdvisor:
    def __init__(self, league_size: int = 12, ppr: bool = True):
        self.league_size = league_size
        self.ppr = ppr  # Points Per Reception scoring
        self.drafted_players = set()
        self.my_team = []
        self.draft_order = []
        
        # Standard roster requirements
        self.roster_requirements = {
            'QB': 1,
            'RB': 2, 
            'WR': 2,
            'TE': 1,
            'FLEX': 1,  # RB/WR/TE
            'PK': 1,
            'DEF': 1,
            'BENCH': 6
        }
        
        # Position scarcity values (higher = draft earlier)
        self.position_scarcity = {
            'QB': 1.0,
            'RB': 1.8,  # Most scarce skill position
            'WR': 1.4,
            'TE': 1.6,  # Fewer elite options
            'PK': 0.5,   # Least important
            'DEF': 0.6
        }
        
    def get_player_rankings(self, season: int = 2023) -> pd.DataFrame:
        """Get comprehensive player rankings with adjusted fantasy points"""
        
        query = '''
            SELECT 
                player_id,
                player_name,
                team_name,
                position,
                fantasy_points,
                games_played,
                CASE 
                    WHEN games_played > 0 THEN fantasy_points / games_played 
                    ELSE 0 
                END as fantasy_points_per_game,
                passing_yards, passing_tds, passing_interceptions,
                rushing_yards, rushing_tds, rushing_attempts,
                receiving_yards, receiving_tds, receptions, targets,
                field_goals_made, extra_points_made,
                fumbles_lost
            FROM nfl_players 
            WHERE season = ? AND games_played > 0
        '''
        
        df = pd.read_sql_query(query, conn, params=[season])
        
        if df.empty:
            return df
            
        # Adjust for PPR if enabled
        if self.ppr:
            df['adjusted_fantasy_points'] = df['fantasy_points'] + df['receptions']
            df['adjusted_ppg'] = df['adjusted_fantasy_points'] / df['games_played']
        else:
            df['adjusted_fantasy_points'] = df['fantasy_points']
            df['adjusted_ppg'] = df['fantasy_points_per_game']
            
        # Apply position scarcity multiplier
        df['draft_value'] = df['adjusted_ppg'] * df['position'].map(self.position_scarcity)
        
        # Project season totals (assuming 17 games for healthy players)
        df['projected_season_points'] = df['adjusted_ppg'] * 17
        
        return df.sort_values('draft_value', ascending=False)
        
    def get_team_defense_rankings(self, season: int = 2023) -> pd.DataFrame:
        """Get team defense rankings"""
        
        query = '''
            SELECT 
                team_id,
                team_name,
                fantasy_points,
                sacks,
                interceptions,
                fumbles_recovered,
                defensive_tds,
                points_allowed_per_game
            FROM nfl_team_defense 
            WHERE season = ?
            ORDER BY fantasy_points DESC
        '''
        
        df = pd.read_sql_query(query, conn, params=[season])
        df['position'] = 'DEF'
        df['draft_value'] = df['fantasy_points'] * self.position_scarcity['DEF']
        
        return df
        
    def get_best_available_players(self, n: int = 20) -> pd.DataFrame:
        """Get best available players not yet drafted"""
        
        # Get all player rankings
        players = self.get_player_rankings()
        defenses = self.get_team_defense_rankings()
        
        # Combine players and defenses
        combined = []
        
        # Add players
        for _, player in players.iterrows():
            if player['player_id'] not in self.drafted_players:
                combined.append({
                    'id': player['player_id'],
                    'name': player['player_name'],
                    'team': player['team_name'],
                    'position': player['position'],
                    'fantasy_points': player['adjusted_fantasy_points'],
                    'ppg': player['adjusted_ppg'],
                    'projected_points': player['projected_season_points'],
                    'draft_value': player['draft_value'],
                    'games_played': player['games_played']
                })
        
        # Add defenses
        for _, defense in defenses.iterrows():
            if f"DEF_{defense['team_id']}" not in self.drafted_players:
                combined.append({
                    'id': f"DEF_{defense['team_id']}",
                    'name': f"{defense['team_name']} DEF",
                    'team': defense['team_name'],
                    'position': 'DEF',
                    'fantasy_points': defense['fantasy_points'],
                    'ppg': defense['fantasy_points'],
                    'projected_points': defense['fantasy_points'],
                    'draft_value': defense['draft_value'],
                    'games_played': 17
                })
        
        # Convert to DataFrame and sort by draft value
        if combined:
            df = pd.DataFrame(combined)
            return df.sort_values('draft_value', ascending=False).head(n)
        else:
            return pd.DataFrame()
            
    def get_positional_needs(self) -> Dict[str, int]:
        """Calculate current roster needs"""
        
        current_roster = {}
        for position in ['QB', 'RB', 'WR', 'TE', 'PK', 'DEF']:
            current_roster[position] = sum(1 for player in self.my_team if player['position'] == position)
            
        needs = {}
        needs['QB'] = max(0, self.roster_requirements['QB'] - current_roster.get('QB', 0))
        needs['RB'] = max(0, self.roster_requirements['RB'] - current_roster.get('RB', 0))
        needs['WR'] = max(0, self.roster_requirements['WR'] - current_roster.get('WR', 0))
        needs['TE'] = max(0, self.roster_requirements['TE'] - current_roster.get('TE', 0))
        needs['PK'] = max(0, self.roster_requirements['PK'] - current_roster.get('PK', 0))
        needs['DEF'] = max(0, self.roster_requirements['DEF'] - current_roster.get('DEF', 0))
        
        # FLEX need (can be filled by RB/WR/TE)
        flex_positions = current_roster.get('RB', 0) + current_roster.get('WR', 0) + current_roster.get('TE', 0)
        total_flex_need = self.roster_requirements['RB'] + self.roster_requirements['WR'] + self.roster_requirements['TE'] + self.roster_requirements['FLEX']
        needs['FLEX'] = max(0, total_flex_need - flex_positions)
        
        return needs
        
    def get_draft_recommendations(self, n: int = 5) -> List[Dict]:
        """Get draft recommendations based on value, need, and strategy"""
        
        best_available = self.get_best_available_players(50)
        needs = self.get_positional_needs()
        
        if best_available.empty:
            return []
            
        recommendations = []
        
        for _, player in best_available.iterrows():
            position = player['position']
            
            # Calculate recommendation score
            score = player['draft_value']  # Base value
            
            # Boost score based on positional need
            if position in needs and needs[position] > 0:
                score *= 1.5
            elif position in ['RB', 'WR', 'TE'] and needs.get('FLEX', 0) > 0:
                score *= 1.2
            
            # Round-based adjustments
            current_round = (len(self.my_team) // self.league_size) + 1
            
            # Don't reach for K/DEF too early
            if position in ['PK', 'DEF'] and current_round < 10:
                score *= 0.3
            
            # Boost elite players slightly
            if player['ppg'] > 20:  # Elite tier
                score *= 1.1
            
            recommendations.append({
                'player': player,
                'score': score,
                'reasoning': self._get_pick_reasoning(player, needs, current_round)
            })
        
        # Sort by recommendation score
        recommendations.sort(key=lambda x: x['score'], reverse=True)
        
        return recommendations[:n]
        
    def _get_pick_reasoning(self, player: Dict, needs: Dict, current_round: int) -> str:
        """Generate reasoning for why to draft this player"""
        
        position = player['position']
        reasons = []
        
        # Value reasoning
        if player['ppg'] > 15:
            reasons.append("High scoring potential")
        elif player['ppg'] > 10:
            reasons.append("Solid production")
            
        # Need reasoning
        if position in needs and needs[position] > 0:
            reasons.append(f"Fills {position} need")
        elif position in ['RB', 'WR', 'TE'] and needs.get('FLEX', 0) > 0:
            reasons.append("FLEX eligible")
            
        # Strategy reasoning
        if position == 'RB' and current_round <= 3:
            reasons.append("RB scarcity - draft early")
        elif position == 'TE' and player['ppg'] > 8:
            reasons.append("Elite TE - limited options")
        elif position in ['PK', 'DEF'] and current_round >= 10:
            reasons.append("Good time for " + position)
            
        # Consistency reasoning
        if player['games_played'] >= 14:
            reasons.append("Durable")
        elif player['games_played'] < 10:
            reasons.append("Injury risk")
            
        return "; ".join(reasons) if reasons else "Available option"
        
    def draft_player(self, player_id: str, player_name: str, position: str, team: str):
        """Add a player to drafted list and my team if it's my pick"""
        
        self.drafted_players.add(player_id)
        
        # If this is my team's pick, add to my roster
        player_info = {
            'id': player_id,
            'name': player_name,
            'position': position,
            'team': team
        }
        
        return player_info
        
    def calculate_snake_draft_picks(self, starting_position: int, num_rounds: int = 15) -> List[int]:
        """Calculate all pick positions in a snake draft given starting position"""
        picks = []
        
        for round_num in range(1, num_rounds + 1):
            if round_num % 2 == 1:  # Odd rounds (1, 3, 5, ...)
                pick_in_round = starting_position
            else:  # Even rounds (2, 4, 6, ...)
                pick_in_round = self.league_size - starting_position + 1
            
            overall_pick = (round_num - 1) * self.league_size + pick_in_round
            picks.append(overall_pick)
        
        return picks

    def simulate_draft(self, my_pick_positions: List[int] = None, starting_position: int = None):
        """Simulate a snake draft and provide pick-by-pick recommendations"""
        
        # Handle snake draft calculation
        if starting_position and not my_pick_positions:
            my_pick_positions = self.calculate_snake_draft_picks(starting_position)
        elif not my_pick_positions and not starting_position:
            print("Error: Please provide either starting_position for snake draft or my_pick_positions for custom draft")
            return
            
        print(f"🏈 FANTASY DRAFT SIMULATOR (Snake Draft)")
        print(f"League Size: {self.league_size} teams")
        print(f"Scoring: {'PPR' if self.ppr else 'Standard'}")
        
        if starting_position:
            print(f"Your draft position: {starting_position}")
            print(f"Your picks: {', '.join(map(str, my_pick_positions[:8]))}...")  # Show first 8 picks
        else:
            print(f"Your picks are at positions: {', '.join(map(str, my_pick_positions))}")
        print("=" * 60)
        
        total_picks = self.league_size * 15  # 15 rounds for complete rosters
        my_picks = set(my_pick_positions)
        
        for pick_num in range(1, total_picks + 1):  # Full draft
            current_round = ((pick_num - 1) // self.league_size) + 1
            pick_in_round = ((pick_num - 1) % self.league_size) + 1
            
            print(f"\nRound {current_round}, Pick {pick_in_round} (Overall #{pick_num})")
            
            if pick_num in my_picks:
                print("🎯 YOUR PICK!")
                recommendations = self.get_draft_recommendations(5)
                
                if recommendations:
                    print("Top Recommendations:")
                    for i, rec in enumerate(recommendations, 1):
                        player = rec['player']
                        print(f"{i}. {player['name']:<25} {player['position']:<3} "
                              f"({player['team']:<12}) - {player['ppg']:4.1f} PPG")
                        print(f"   Reasoning: {rec['reasoning']}")
                        
                    # Auto-draft the top recommendation for simulation
                    top_pick = recommendations[0]['player']
                    picked_player = self.draft_player(
                        top_pick['id'], top_pick['name'], 
                        top_pick['position'], top_pick['team']
                    )
                    self.my_team.append(picked_player)
                    print(f"✅ Selected: {picked_player['name']} ({picked_player['position']})")
                    
                else:
                    print("No recommendations available.")
                    
            else:
                # Simulate other teams' picks with realistic strategy
                best_available = self.get_best_available_players(50)
                if not best_available.empty:
                    # Filter based on realistic draft strategy
                    filtered_players = []
                    
                    # Don't draft DEF/PK until round 10+
                    if current_round < 10:
                        for _, player in best_available.iterrows():
                            if player['position'] not in ['DEF', 'PK']:
                                filtered_players.append(player)
                    else:
                        filtered_players = [row for _, row in best_available.iterrows()]
                    
                    if filtered_players:
                        # Simulate realistic positional needs
                        import random
                        
                        # Early rounds: prefer RB/WR (skill positions)
                        if current_round <= 6:
                            skill_players = [p for p in filtered_players if p['position'] in ['RB', 'WR']]
                            if skill_players and random.random() < 0.7:  # 70% chance to pick skill position
                                filtered_players = skill_players
                        
                        # Mid rounds: QB becomes more attractive
                        elif current_round <= 8:
                            if random.random() < 0.4:  # 40% chance to target QB
                                qb_players = [p for p in filtered_players if p['position'] == 'QB']
                                if qb_players:
                                    filtered_players = qb_players
                        
                        # Late rounds: TE, DEF, PK become viable
                        # (filtered_players already includes these after round 10)
                        
                        # Pick from top 3 of filtered options
                        pick_options = filtered_players[:3]
                        pick_idx = random.choice([0, 0, 1])  # Bias toward best available
                        pick_idx = min(pick_idx, len(pick_options) - 1)
                        
                        picked = pick_options[pick_idx]
                        self.draft_player(picked['id'], picked['name'], 
                                        picked['position'], picked['team'])
                        print(f"Team {pick_in_round} selects: {picked['name']} ({picked['position']})")
                    else:
                        print(f"Team {pick_in_round} passes (no suitable players)")
                    
        # Show final team
        print(f"\n🏆 YOUR FINAL TEAM:")
        print("-" * 50)
        position_groups = {}
        for player in self.my_team:
            pos = player['position']
            if pos not in position_groups:
                position_groups[pos] = []
            position_groups[pos].append(player)
            
        # Show starters first, then bench
        starter_positions = ['QB', 'RB', 'WR', 'TE', 'PK', 'DEF']
        
        print("STARTERS:")
        for pos in starter_positions:
            if pos in position_groups:
                required = self.roster_requirements.get(pos, 1)
                starters = position_groups[pos][:required]
                print(f"  {pos}: {', '.join([p['name'] for p in starters])}")
        
        # Show FLEX if we have extra RB/WR/TE
        flex_eligible = []
        for pos in ['RB', 'WR', 'TE']:
            if pos in position_groups:
                required = self.roster_requirements.get(pos, 0)
                extras = position_groups[pos][required:]
                flex_eligible.extend(extras)
        
        if flex_eligible:
            print(f"  FLEX: {flex_eligible[0]['name']} ({flex_eligible[0]['position']})")
        
        # Show bench
        bench_players = []
        for pos in starter_positions:
            if pos in position_groups:
                required = self.roster_requirements.get(pos, 1)
                if pos in ['RB', 'WR', 'TE']:
                    required += 1  # Account for FLEX
                bench = position_groups[pos][required:]
                bench_players.extend(bench)
        
        if bench_players:
            print(f"\nBENCH:")
            for player in bench_players:
                print(f"  • {player['name']} ({player['position']}, {player['team']})")
        
        print(f"\nTotal Players Drafted: {len(self.my_team)}")

def main():
    parser = argparse.ArgumentParser(description='Fantasy Football Draft Advisor')
    parser.add_argument('--league-size', type=int, default=12, help='League size (default: 12)')
    parser.add_argument('--ppr', action='store_true', help='Use PPR scoring')
    parser.add_argument('--my-picks', nargs='+', type=int, help='Your draft pick positions (e.g., 3 22 27)')
    parser.add_argument('--draft-position', type=int, help='Your starting position in snake draft (1-12)')
    parser.add_argument('--simulate', action='store_true', help='Run draft simulation')
    
    args = parser.parse_args()
    
    advisor = FantasyDraftAdvisor(league_size=args.league_size, ppr=args.ppr)
    
    try:
        if args.simulate and (args.my_picks or args.draft_position):
            if args.draft_position:
                advisor.simulate_draft(starting_position=args.draft_position)
            else:
                advisor.simulate_draft(my_pick_positions=args.my_picks)
        else:
            # Show analysis and recommendations
            print("🏈 FANTASY FOOTBALL DRAFT ANALYSIS")
            print("=" * 50)
            
            # Show best available players
            print("\n🏆 TOP AVAILABLE PLAYERS:")
            best_available = advisor.get_best_available_players(20)
            
            if not best_available.empty:
                for i, (_, player) in enumerate(best_available.iterrows(), 1):
                    print(f"{i:2d}. {player['name']:<25} {player['position']:<3} "
                          f"- {player['ppg']:4.1f} PPG (Proj: {player['projected_points']:5.1f})")
            else:
                print("No player data available. Run build_nfl_database.py first.")
                
            # Show top recommendations
            print("\n🎯 DRAFT RECOMMENDATIONS:")
            recommendations = advisor.get_draft_recommendations(10)
            
            for i, rec in enumerate(recommendations, 1):
                player = rec['player']
                print(f"{i:2d}. {player['name']:<25} {player['position']:<3} - {rec['reasoning']}")
                
            print(f"\n💡 Snake Draft Usage: python draft_advisor.py --simulate --draft-position 3")
            print(f"   This simulates a 12-team snake draft starting in position 3")
            print(f"   Your picks would be: 3, 22, 27, 46, 51, 70, 75, 94...")
            print(f"\n💡 Custom Draft Usage: python draft_advisor.py --simulate --my-picks 3 22 27 46")
            print(f"   This simulates a draft with custom pick positions")
            
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure to run 'python build_nfl_database.py' first to create the database.")
    finally:
        conn.close()

if __name__ == "__main__":
    main()