"""
End-to-End Simulation Generation Pipeline
Takes a scenario as input and produces a complete, validated simulation as output.
"""

import json
import logging
from pathlib import Path
from typing import Dict
from datetime import datetime

# Import your modular components
from src.prompt_and_test_data_generator import generatePrompt, generateTestData
from src.evaluator import (
    evaluate_actor_prompt,
    evaluate_critic_prompt,
    evaluate_character_consistency,
    evaluate_test_data_quality,
    generate_quality_summary,
    determine_refinement_need
)
from src.refiner import execute_refinement_process

# Import data
from data.golden_prompts import GOLDEN_PROMPT_EXAMPLES
from data.golden_test_data import GOLDEN_CONV_EXAMPLE


# Create output directories BEFORE setting up logging
Path("outputs/simulations").mkdir(parents=True, exist_ok=True)
Path("outputs/logs").mkdir(parents=True, exist_ok=True)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('outputs/logs/pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SimulationPipeline:
    """
    End-to-End Simulation Generation Pipeline
    
    Input: Business scenario description
    Output: Complete, validated simulation with prompts and test data
    """
    
    def __init__(self, config: Dict = None):
        self.config = config or {
            "max_refinement_iterations": 3,
            "save_results": True
        }
        self.prompt_example = GOLDEN_PROMPT_EXAMPLES[1]
        self.conversation_example = GOLDEN_CONV_EXAMPLE[1]
        self.golden_prompt = GOLDEN_PROMPT_EXAMPLES[0]
        self.golden_conversation = GOLDEN_CONV_EXAMPLE[0]
    
    def create_simulation(self, scenario_details: str, scenario_name: str = None) -> Dict:
        """
        Main pipeline method: Create complete simulation from scenario
        """
        
        if not scenario_name:
            scenario_name = f"simulation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        logger.info(f"Starting E2E pipeline for scenario: {scenario_name}")
        
        pipeline_results = {
            "scenario_name": scenario_name,
            "scenario_details": scenario_details,
            "timestamp": datetime.now().isoformat(),
            "pipeline_success": True,
            "errors": []
        }
        
        try:
            # Stage 1: Generate Prompts
            logger.info("Stage 1: Generating prompts...")
            prompt_result = generatePrompt(scenario_details, self.prompt_example)
            
            if not prompt_result["success"]:
                pipeline_results["pipeline_success"] = False
                pipeline_results["errors"].append(f"Prompt generation failed: {prompt_result['error']}")
                return pipeline_results
            
            logger.info("Prompts generated successfully")
            
            # Stage 2: Generate Test Data
            logger.info("Stage 2: Generating test data...")
            test_data_result = generateTestData(
                scenario_details,
                prompt_result["actor_prompt"],
                self.conversation_example
            )
            # print("Test Data Result:", test_data_result)  # Debug print
            
            if not test_data_result["success"]:
                pipeline_results["pipeline_success"] = False
                pipeline_results["errors"].append(f"Test data generation failed: {test_data_result['error']}")
                return pipeline_results
            
            logger.info(f"Test data generated successfully ({test_data_result['num_pairs']} pairs)")
            
            # Stage 3: Evaluation
            logger.info("Stage 3: Evaluating generated content...")
            
            # Direct evaluation calls
            actor_eval = evaluate_actor_prompt(
                prompt_result["actor_prompt"],
                scenario_details,
                self.golden_prompt
            )
            
            critic_eval = evaluate_critic_prompt(
                prompt_result["critic_prompt"],
                prompt_result["actor_prompt"],
                scenario_details,
                self.golden_prompt
            )
            
            char_eval = evaluate_character_consistency(
                test_data_result["conversation_pairs"],
                prompt_result["actor_prompt"],
                scenario_details
            )
            
            test_eval = evaluate_test_data_quality(
                test_data_result["conversation_pairs"],
                prompt_result["actor_prompt"],
                scenario_details,
                self.golden_conversation
            )
            
            # Check for evaluation failures
            evaluation_errors = []
            if not actor_eval["success"]:
                evaluation_errors.append(f"Actor evaluation failed: {actor_eval['error']}")
            if not critic_eval["success"]:
                evaluation_errors.append(f"Critic evaluation failed: {critic_eval['error']}")
            if not char_eval["success"]:
                evaluation_errors.append(f"Character evaluation failed: {char_eval['error']}")
            if not test_eval["success"]:
                evaluation_errors.append(f"Test data evaluation failed: {test_eval['error']}")
            
            if evaluation_errors:
                pipeline_results["pipeline_success"] = False
                pipeline_results["errors"].extend(evaluation_errors)
                return pipeline_results
            
            # Build evaluation results
            evaluation_results = {
                "evaluation_success": True,
                "actor_prompt_evaluation": actor_eval["evaluation"],
                "critic_prompt_evaluation": critic_eval["evaluation"],
                "character_consistency_evaluation": char_eval["evaluation"],
                "test_data_evaluation": test_eval["evaluation"],
                "critical_issues": [],
                "errors": []
            }
            
            # Check for critical character issues
            char_score = char_eval["evaluation"]["overall_character_score"]
            if char_score < 5.0:
                evaluation_results["critical_issues"].append("CRITICAL: Character consistency failure")
                logger.warning("WARNING: Critical character consistency failure detected!")
            
            # Generate quality summary
            evaluation_results["overall_quality_summary"] = generate_quality_summary(evaluation_results)
            evaluation_results["refinement_required"] = determine_refinement_need(evaluation_results)
            
            logger.info("Evaluation completed successfully")
            
            # Stage 4: Refinement (if needed)
            logger.info("Stage 4: Refinement process...")
            
            # Prepare data for refinement
            prompts_dict = {
                "actor_prompt": prompt_result["actor_prompt"],
                "critic_prompt": prompt_result["critic_prompt"]
            }
            
            test_data_dict = {
                "test_data": test_data_result["conversation_pairs"],
                "num_test_pairs": test_data_result["num_pairs"]
            }
            
            refinement_result = execute_refinement_process(
                prompts_dict,
                test_data_dict,
                evaluation_results,
                scenario_details,
                self.golden_prompt,
                self.golden_conversation,
                evaluate_func=self._evaluate_for_refinement,
                max_iterations=self.config["max_refinement_iterations"]
            )
            
            logger.info(f"Refinement completed ({refinement_result['iterations_completed']} iterations)")
            
            # Create final simulation package
            final_simulation = {
                "simulation_id": scenario_name,
                "scenario": scenario_details,
                "actor_prompt": refinement_result["final_prompts"]["actor_prompt"],
                "critic_prompt": refinement_result["final_prompts"]["critic_prompt"],
                "test_data": refinement_result["final_test_data"]["test_data"],
                "quality_metrics": refinement_result["final_evaluation"]["overall_quality_summary"],
                "ready_for_production": refinement_result["final_evaluation"]["overall_quality_summary"]["overall_pipeline_status"]["both_components_ready"],
                "iterations_completed": refinement_result["iterations_completed"],
                "creation_timestamp": datetime.now().isoformat()
            }
            
            # Store all results
            pipeline_results.update({
                "stage_1_prompts": prompt_result,
                "stage_2_test_data": test_data_result,
                "stage_3_evaluation": evaluation_results,
                "stage_4_refinement": refinement_result,
                "final_simulation": final_simulation
            })
            
            # Save results if configured
            if self.config["save_results"]:
                self._save_results(scenario_name, pipeline_results)
            
            logger.info(f"E2E pipeline completed successfully for {scenario_name}")
            
        except Exception as e:
            logger.error(f"Pipeline failed: {str(e)}")
            pipeline_results["pipeline_success"] = False
            pipeline_results["errors"].append(f"Pipeline error: {str(e)}")
        
        return pipeline_results
    
    def _evaluate_for_refinement(self, prompts: Dict, test_data: Dict, scenario_details: str, golden_example: Dict, golden_conversation: Dict) -> Dict:
        """Simplified evaluation function for refinement iterations"""
        
        # Direct evaluation calls (same as main pipeline)
        actor_eval = evaluate_actor_prompt(prompts["actor_prompt"], scenario_details, golden_example)
        critic_eval = evaluate_critic_prompt(prompts["critic_prompt"], prompts["actor_prompt"], scenario_details, golden_example)
        char_eval = evaluate_character_consistency(test_data["test_data"], prompts["actor_prompt"], scenario_details)
        test_eval = evaluate_test_data_quality(test_data["test_data"], prompts["actor_prompt"], scenario_details, golden_conversation)
        
        # Build evaluation results
        evaluation_results = {
            "evaluation_success": True,
            "actor_prompt_evaluation": actor_eval["evaluation"] if actor_eval["success"] else None,
            "critic_prompt_evaluation": critic_eval["evaluation"] if critic_eval["success"] else None,
            "character_consistency_evaluation": char_eval["evaluation"] if char_eval["success"] else None,
            "test_data_evaluation": test_eval["evaluation"] if test_eval["success"] else None,
            "critical_issues": [],
            "errors": []
        }
        
        # Check for critical issues
        if char_eval["success"] and char_eval["evaluation"]["overall_character_score"] < 5.0:
            evaluation_results["critical_issues"].append("CRITICAL: Character consistency failure")
        
        # Generate summary
        evaluation_results["overall_quality_summary"] = generate_quality_summary(evaluation_results)
        evaluation_results["refinement_required"] = determine_refinement_need(evaluation_results)
        
        return evaluation_results
    
    def _save_results(self, scenario_name: str, results: Dict):
        """Save pipeline results to file"""
        output_path = f"outputs/simulations/{scenario_name}_results.json"
        with open(output_path, 'w',encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        logger.info(f"Results saved to {output_path}")
    
    def print_summary(self, results: Dict):
        """Print formatted results summary"""
        print("E2E PIPELINE RESULTS")
        if results["pipeline_success"]:
            sim = results["final_simulation"]
            metrics = sim["quality_metrics"]
            
            print(f"Scenario: {results['scenario_name']}")
            print(f"Production Ready: {sim['ready_for_production']}")
            print(f"Design Quality: {metrics['sim_design_quality']['score']}/10")  
            print(f"Validation Quality: {metrics['sim_validation_quality']['score']}/10")
            print(f"Refinement Iterations: {results['stage_4_refinement']['iterations_completed']}")
            
            if sim['ready_for_production']:
                print("\n SIMULATION READY FOR PRODUCTION")
            else:
                print("\n SIMULATION NEEDS IMPROVEMENT")
                
        else:
            print(" PIPELINE FAILED")
            for error in results["errors"]:
                print(f"  - {error}")


def main():
    """Example usage"""
    
    scenario = """
    Scenario: FundMetric Full Cycle Sales / Discovery: Uncover needs and address concerns
    User Instructions
    In this text-based chat simulation, you'll continue your role as a Full-Cycle Sales Representative at FundMetric, a financial SaaS platform designed to help mid-sized investment firms modernize their reporting, analytics, and compliance operations.

    Background:
    Last week, Jonathan Pierce, Chief Operations Officer at Westbrook Family Office, completed a contact form on FundMetric's website requesting more information. You sent an introductory email highlighting how family offices like theirs have streamlined reporting and compliance using your platform. Jonathan responded, expressing interest in a conversation, mentioning they're "exploring options to modernize their reporting processes" but are "cautious about making significant changes to their workflows."
    Westbrook Family Office manages approximately $300M in assets for three related families. From your research on LinkedIn and their website, you've learned they have about 12 team members and have been using traditional methods for reporting and compliance. They appear to be a good fit for FundMetric based on their size and industry focus.
    You're now joining a scheduled 30-minute discovery call with Jonathan. This is your first live conversation, so building rapport and understanding their specific situation will be crucial before diving into product details.

    About FundMetric:
    FundMetric was founded in 2019 by former wealth management professionals who experienced firsthand the reporting and compliance challenges faced by mid-sized investment firms. Our all-in-one platform serves investment managers, family offices, and RIAs with $50M-$1B AUM.

    Core Platform Capabilities:
    Automated Portfolio Reporting: Generate client-ready reports in minutes using customizable templates. Clients can create quarterly performance reports in 75% less time than manual methods, with drag-and-drop customization for different stakeholders.
    Real-Time Performance Analytics: Access cross-account insights with integrated benchmarking. The platform provides daily performance updates across all accounts and asset classes, with comparison against over 200 industry benchmarks.
    Compliance Workflow Management: Track, document, and export compliance activities with audit-ready records. Our compliance module includes pre-built templates for SEC and state regulatory requirements, with automated alerts for filing deadlines.
    Custodian Integrations: Out-of-the-box connections with major custodians (Schwab, Fidelity, TD Ameritrade, etc.) enable daily data synchronization without manual imports. New custodian connections typically require 3-5 business days to establish.
    
    Implementation Process:
    Standard implementation takes 3-4 weeks from contract signing to full deployment
    White-glove data migration service handles historical performance data
    Training program includes both live sessions and on-demand resources
    Dedicated implementation specialist assigned to each new client

    Client Success Stories:
    Riverview Capital (Family Office, $450M AUM) reduced reporting time by 85%
    Alpine Advisors (RIA, $200M AUM) eliminated 20+ hours of manual data entry monthly
    Meridian Wealth (Multi-Family Office, $650M AUM) streamlined SEC compliance processes

    Pricing Structure:
    Core Platform: $850/month for 3 users (includes reporting, analytics, and basic compliance)
    Compliance Pro Module: +$300/month (advanced regulatory filing tools and audit support)
    Implementation: Starting at $5,000 one-time (includes data migration and training)
    Additional Users: $150/user/month
    Enterprise Options: Custom pricing available for firms with 10+ users or $1B+ AUM

    Assessment notes
    These instructions are accessible within the simulation.
    Expected time for this simulation is 5-10 minutes, with a 20-minute session limit.
    """
    
    pipeline = SimulationPipeline()
    results = pipeline.create_simulation(
        scenario_details=scenario,
        scenario_name="fintech_outbound_sales"
    )
    
    pipeline.print_summary(results)

    print("Final Sim Actor Prompt:\n", results.get("final_simulation", {}).get("actor_prompt", "N/A"))
    print("Final Sim Critic Prompt:\n", results.get("final_simulation", {}).get("critic_prompt", "N/A"))
    print("Final Sim Test Data:\n", results.get("final_simulation", {}).get("test_data", "N/A"))
    return results


if __name__ == "__main__":
    results = main()
