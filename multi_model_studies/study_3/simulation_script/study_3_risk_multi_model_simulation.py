#!/usr/bin/env python3
"""
Study 2b Multi-Model Risk-Taking Scenario Simulation

This script replicates the original Study 2b risk-taking simulation
with multiple LLM models using the unified portal.py interface.

Models to Test:
- GPT-4
- GPT-4o  
- Llama-3.3-70B-Instruct
- DeepSeek-V3

Data Flow:
1. Load York human behavioral data
2. Extract personality descriptions (bfi_expanded)
3. Generate risk-taking scenario prompts using risk_taking.py
4. Run simulations across multiple models
5. Save results for behavioral validation analysis
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
import math
from numbers import Real
from typing import Any, Dict, Optional, Tuple

import pandas as pd
from tenacity import retry, stop_after_attempt, wait_exponential

# Add shared modules to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'shared'))  # multi_model_studies/shared
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from risk_taking import get_prompt
from portal import get_model_response
from agent_lightning_setup import RiskLightningManager

RISK_SCENARIO_MAP = {
    "Investment": "risk_1_1",
    "Extreme_Sports": "risk_2_1",
    "Entrepreneurial_Venture": "risk_3_1",
    "Confessing_Feelings": "risk_4_1",
    "Study_Overseas": "risk_5_1",
}
MAX_RISK_DISTANCE = 9.0  # ratings are 1-10, so max absolute gap is 9 points

# Thread-safe logging
log_lock = threading.Lock()

def safe_print(message, prefix="INFO"):
    """Thread-safe printing with timestamp and prefix"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    with log_lock:
        print(f"[{timestamp}] {prefix}: {message}")

def extract_jsons(text):
    """Extract and parse JSON objects from text response"""
    # Try to find JSON objects in the response
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.findall(json_pattern, text, re.DOTALL)

    extracted_jsons = []
    for match in matches:
        try:
            json_obj = json.loads(match)
            extracted_jsons.append(json_obj)
        except json.JSONDecodeError:
            continue

    if not extracted_jsons:
        # Try to parse the entire response as JSON
        try:
            json_obj = json.loads(text.strip())
            extracted_jsons.append(json_obj)
        except json.JSONDecodeError:
            pass

    return extracted_jsons

def validate_risk_response(response_dict):
    """Validate that the risk response contains expected fields"""
    required_fields = ['Investment', 'Extreme_Sports', 'Entrepreneurial_Venture', 'Confessing_Feelings', 'Study_Overseas']

    if not isinstance(response_dict, dict):
        return False, "Response is not a dictionary"

    missing_fields = [field for field in required_fields if field not in response_dict]
    if missing_fields:
        return False, f"Missing required fields: {missing_fields}"

    # Check if values are numeric (ratings)
    for field in required_fields:
        value = response_dict.get(field)
        if not isinstance(value, (int, float)) or not (1 <= value <= 10):
            return False, f"Invalid value for {field}: {value} (expected 1-10)"

    return True, "Valid response"


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    return not math.isnan(float(value))


def _compute_similarity_reward(model_payload: Dict[str, Any], participant_data: Dict[str, Any]) -> Tuple[float, str]:
    """Compare model predictions to human data and return a normalized reward."""
    diffs = []
    for scenario, human_col in RISK_SCENARIO_MAP.items():
        human_val = participant_data.get(human_col)
        model_val = model_payload.get(scenario)
        if not _is_number(human_val) or not _is_number(model_val):
            continue
        diffs.append(abs(float(model_val) - float(human_val)))

    if not diffs:
        return 0.0, "No overlapping human ratings for reward computation"

    mae = sum(diffs) / len(diffs)
    reward = max(0.0, 1.0 - (mae / MAX_RISK_DISTANCE))
    return reward, f"MAE vs human ({len(diffs)} scenarios): {mae:.2f}"


def parse_model_response(response: Any, participant_data: Dict[str, Any]) -> Tuple[Dict[str, Any], float, str]:
    """Convert a raw model response into a payload, reward, and validation info."""
    if isinstance(response, str):
        extracted_jsons = extract_jsons(response)

        if extracted_jsons:
            for json_obj in extracted_jsons:
                is_valid, validation_msg = validate_risk_response(json_obj)
                if is_valid:
                    reward, similarity_msg = _compute_similarity_reward(json_obj, participant_data)
                    return json_obj, reward, similarity_msg

            _, validation_msg = validate_risk_response(extracted_jsons[0])
            return (
                {"error": f"Invalid response format: {validation_msg}", "raw_response": response},
                0.0,
                validation_msg,
            )

        return {"error": f"No JSON found in response: {response}"}, 0.0, "No JSON found"

    if isinstance(response, dict):
        is_valid, validation_msg = validate_risk_response(response)
        if is_valid:
            reward, similarity_msg = _compute_similarity_reward(response, participant_data)
            return response, reward, similarity_msg
        return {"error": f"Invalid response format: {validation_msg}", "raw_response": response}, 0.0, validation_msg

    return {"error": f"Unexpected response type: {type(response)}"}, 0.0, "Unexpected response type"

def load_york_data():
    """Load and preprocess York behavioral data"""
    script_path = Path(__file__).resolve()
    repo_root = script_path.parents[3]
    data_path = repo_root / 'raw_data' / 'york_data_clean.csv'
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    data = pd.read_csv(data_path)
    print(f"Loaded York data shape: {data.shape}")
    
    # Filter for good English comprehension (value 5 = excellent)
    data = data[data['8) English language reading/comprehension ability:'] == 5]
    # Remove rows with null values in bfi6 column (index 17)
    data = data.dropna(subset=[data.columns[17]])
    
    print(f"Filtered data shape: {data.shape}")
    return data

@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=60))
def process_participant_risk_with_retry(
    participant_data,
    model,
    temperature=0.0,
    lightning_manager: Optional[RiskLightningManager] = None,
):
    """Process a single participant with enhanced retry logic and refinement loop"""
    max_refinement_attempts = 3  # Максимум попыток улучшения persona
    refinement_attempt = 0
    
    # Отслеживаем лучший результат
    best_payload = None
    best_reward = -1.0
    best_validation_msg = None
    
    lightning_ctx = None
    
    while True:
        prompt = ""
        response_snapshot: Any = ""

        try:
            personality = participant_data['bfi_expanded']
            if lightning_manager:
                # При первой попытке rollout_id=None, при последующих используем тот же rollout_id
                lightning_ctx = lightning_manager.prepare_run(
                    participant_data,
                    model=model,
                    temperature=temperature,
                    rollout_id=lightning_ctx.rollout_id if lightning_ctx else None,
                )
                personality = lightning_ctx.persona_text

            prompt = get_prompt(personality)
            response = get_model_response(model, prompt, temperature=temperature)
            response_snapshot = response
            payload, reward, validation_msg = parse_model_response(response, participant_data)

            # Обновляем лучший результат
            if reward > best_reward:
                best_reward = reward
                best_payload = payload
                best_validation_msg = validation_msg

            if lightning_manager and lightning_ctx:
                lightning_manager.complete_run(
                    lightning_ctx,
                    prompt=prompt,
                    raw_response=response_snapshot,
                    final_payload=payload,
                    reward=reward,
                    validation_msg=validation_msg,
                )
                
                # Если reward достиг порога или превысили лимит попыток - возвращаем лучший результат
                if reward >= lightning_manager.refine_threshold or refinement_attempt >= max_refinement_attempts:
                    # Убеждаемся что возвращаем лучший результат
                    if best_payload is not None:
                        return best_payload
                    return payload
                
                # Иначе увеличиваем счетчик и повторяем с обновленной persona
                refinement_attempt += 1
                continue  # Повторяем цикл с обновленной persona

            # Если Lightning не используется, просто возвращаем результат
            return payload

        except Exception as e:
            if lightning_manager and lightning_ctx:
                lightning_manager.complete_run(
                    lightning_ctx,
                    prompt=prompt,
                    raw_response=response_snapshot,
                    final_payload={"error": f"Processing error: {str(e)}"},
                    reward=0.0,
                    validation_msg=str(e),
                )
            # Это вызовет механизм retry через декоратор
            raise Exception(f"Processing error: {str(e)}")
    
    # Fallback: возвращаем лучший результат если цикл завершился неожиданно
    if best_payload is not None:
        return best_payload
    return {"error": "No valid result obtained"}


def process_participant_risk(
    participant_data,
    model,
    temperature=0.0,
    lightning_manager: Optional[RiskLightningManager] = None,
):
    """Process a single participant for risk-taking scenarios with fallback"""
    try:
        return process_participant_risk_with_retry(participant_data, model, temperature, lightning_manager=lightning_manager)
    except Exception as e:
        # Final fallback after all retries failed
        return {"error": f"All retries failed: {str(e)}"}

def run_simulation_for_model(model, participants_data, temperature, output_dir, lightning_manager: Optional[RiskLightningManager] = None):
    """Run simulation for a single model - designed for parallel execution"""
    simulation_id = f"{model}_temp{temperature}"

    # Start message
    safe_print(f"Starting simulation: {model} (temp={temperature})", "START")

    start_time = time.time()

    try:
        results = []
        batch_size = 25

        # Process participants in batches
        for i in range(0, len(participants_data), batch_size):
            batch = participants_data[i:i+batch_size]
            safe_print(f"[{model}] Processing batch {i//batch_size + 1} (participants {i+1}-{min(i+batch_size, len(participants_data))})", "BATCH")

            batch_results = []
            for participant in batch:
                result = process_participant_risk(participant, model, temperature, lightning_manager=lightning_manager)
                batch_results.append(result)
                time.sleep(0.1)  # Small delay to avoid rate limits

            results.extend(batch_results)
            safe_print(f"[{model}] Completed batch {i//batch_size + 1}", "BATCH")

        # Save results
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        filename = f"risk_{model}_temp{temperature}.json"
        with open(output_path / filename, 'w') as f:
            json.dump(results, f, indent=2)

        # Calculate success rate
        successful = sum(1 for r in results if not (isinstance(r, dict) and 'error' in r))
        failed_count = len(results) - successful
        success_rate = (successful / len(results)) * 100
        duration = time.time() - start_time

        if failed_count > 0:
            safe_print(f"Completed {simulation_id} in {duration:.1f}s - WARNING: {failed_count} participants failed", "WARN")
        else:
            safe_print(f"Completed {simulation_id} in {duration:.1f}s - All participants successful", "SUCCESS")

        return (simulation_id, results)

    except Exception as e:
        duration = time.time() - start_time
        safe_print(f"Failed {simulation_id} after {duration:.1f}s - Error: {str(e)}", "ERROR")
        return (simulation_id, {"error": str(e)})

def run_risk_simulation(participants_data, model, temperature, output_dir, lightning_manager: Optional[RiskLightningManager] = None):
    """Run risk-taking simulation for a specific model"""
    print(f"\nStarting risk simulation: {model} with temperature {temperature}")
    
    results = []
    batch_size = 25
    
    # Process participants in batches
    for i in range(0, len(participants_data), batch_size):
        batch = participants_data[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1} (participants {i+1}-{min(i+batch_size, len(participants_data))})")
        
        batch_results = []
        for participant in batch:
            result = process_participant_risk(participant, model, temperature, lightning_manager=lightning_manager)
            batch_results.append(result)
            time.sleep(0.1)  # Small delay to avoid rate limits
        
        results.extend(batch_results)
        print(f"Completed batch {i//batch_size + 1}")
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    filename = f"risk_{model}_temp{temperature}.json"
    with open(output_path / filename, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Calculate success rate
    successful = sum(1 for r in results if not (isinstance(r, dict) and 'error' in r))
    success_rate = (successful / len(results)) * 100
    
    print(f"Completed {model}: {successful}/{len(results)} successful ({success_rate:.1f}%)")
    return results

def retry_failed_participants(results, participants_data, model, temperature, lightning_manager: Optional[RiskLightningManager] = None):
    """Retry failed participants with exponential backoff"""
    print(f"Retrying failed participants for {model}")
    
    for i, result in enumerate(results):
        if isinstance(result, dict) and 'error' in result:
            print(f"Retrying participant {i}")
            for attempt in range(3):  # Max 3 retry attempts
                try:
                    wait_time = 2 ** attempt  # Exponential backoff
                    time.sleep(wait_time)
                    
                    new_result = process_participant_risk(participants_data[i], model, temperature, lightning_manager=lightning_manager)
                    if not (isinstance(new_result, dict) and 'error' in new_result):
                        results[i] = new_result
                        print(f"Successfully retried participant {i}")
                        break
                except Exception as e:
                    print(f"Retry attempt {attempt + 1} failed for participant {i}: {str(e)}")
            
            if isinstance(results[i], dict) and 'error' in results[i]:
                print(f"All retry attempts failed for participant {i}")
    
    return results

def main():
    """Main execution function with parallel model execution"""
    parser = argparse.ArgumentParser(
        description="Risk-taking simulation with optional Agent Lightning persona optimization.",
    )
    parser.add_argument("--use-lightning", action="store_true", help="Enable Agent Lightning tracing and persona optimization.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature for model generation.")
    parser.add_argument("--output-dir", type=str, default="study_4_risk_results", help="Directory where results are stored.")
    args = parser.parse_args()

    models_to_test = [
        # 'openai-gpt-3.5-turbo-0125',
        # "gpt-4",
        # "gpt-4o",
        # "llama",
        "deepseek"
    ]

    temperature = args.temperature
    output_dir = args.output_dir
    
    print("="*80)
    print("Study 2b Multi-Model Risk-Taking Scenario Simulation")
    print("="*80)

    # Load data
    data = load_york_data()
    participants_data = data.to_dict('records')
    for idx, row in enumerate(participants_data):
        row["_participant_id"] = row.get("_participant_id") or f"participant_{idx}"
        row["_row_index"] = idx
    
    print(f"Prepared {len(participants_data)} participants for risk simulation")
    print(f"Models: {models_to_test}")
    print(f"Temperature: {temperature}")
    print(f"Total models to test: {len(models_to_test)}")
    print("="*80)

    all_results = {}
    start_time = time.time()
    lightning_managers: Dict[str, RiskLightningManager] = {}

    if args.use_lightning:
        safe_print("Agent Lightning enabled. Running simulations sequentially for deterministic telemetry.", "INFO")
        for idx, model in enumerate(models_to_test, start=1):
            manager = RiskLightningManager(output_dir=output_dir, model_name=model)
            lightning_managers[model] = manager
            key, result = run_simulation_for_model(
                model,
                participants_data,
                temperature,
                output_dir,
                lightning_manager=manager,
            )
            all_results[key] = result
            safe_print(f"Progress: {idx}/{len(models_to_test)} simulations completed", "PROGRESS")
    else:
        # Use ThreadPoolExecutor for parallel execution across models
        with ThreadPoolExecutor(max_workers=len(models_to_test)) as executor:
            futures = [
                executor.submit(run_simulation_for_model, model, participants_data, temperature, output_dir, None)
                for model in models_to_test
            ]

            # Collect results as they complete
            completed_count = 0
            total_jobs = len(futures)

            for future in as_completed(futures):
                key, result = future.result()
                all_results[key] = result
                completed_count += 1

                # Progress update
                safe_print(f"Progress: {completed_count}/{total_jobs} simulations completed", "PROGRESS")

    total_duration = time.time() - start_time

    # Enhanced retry logic for failed participants
    print("\n" + "="*60)
    print("RETRY PHASE - Processing Failed Participants")
    print("="*60)

    retry_results = {}
    for model in models_to_test:
        simulation_id = f"{model}_temp{temperature}"
        manager = lightning_managers.get(model)
        if simulation_id in all_results and isinstance(all_results[simulation_id], list):
            results = all_results[simulation_id]
            failed_count = sum(1 for r in results if isinstance(r, dict) and 'error' in r)

            if failed_count > 0:
                safe_print(f"Retrying {failed_count} failed participants for {model}", "RETRY")
                updated_results = retry_failed_participants(results, participants_data, model, temperature, lightning_manager=manager)
                all_results[simulation_id] = updated_results

                # Save updated results
                output_path = Path(output_dir)
                filename = f"risk_{model}_temp{temperature}_retried.json"
                with open(output_path / filename, 'w') as f:
                    json.dump(updated_results, f, indent=2)

                retry_results[model] = updated_results
            else:
                safe_print(f"No failed participants to retry for {model}", "RETRY")

    # Final summary
    print("\n" + "="*80)
    print("SIMULATION SUMMARY")
    print("="*80)
    print(f"Total execution time: {total_duration:.1f} seconds")
    print(f"Completed simulations: {len(all_results)}")

    # Categorize results
    successful_sims = []
    failed_sims = []

    for model in models_to_test:
        simulation_id = f"{model}_temp{temperature}"
        if simulation_id in all_results:
            result = all_results[simulation_id]
            if isinstance(result, dict) and 'error' in result:
                failed_sims.append(simulation_id)
                print(f"  {simulation_id}: FAILED - {result.get('error', 'Unknown error')}")
            else:
                # Check for partial failures
                if isinstance(result, list):
                    total = len(result)
                    successful = sum(1 for r in result if not (isinstance(r, dict) and 'error' in r))
                    failed = total - successful
                    success_rate = (successful / total) * 100

                    if failed > 0:
                        print(f"  {simulation_id}: SUCCESS with {failed} failed participants ({success_rate:.1f}% success)")
                    else:
                        print(f"  {simulation_id}: SUCCESS (100% success)")
                    successful_sims.append(simulation_id)
                else:
                    successful_sims.append(simulation_id)
        else:
            failed_sims.append(simulation_id)
            print(f"  {simulation_id}: MISSING")

    if failed_sims:
        print(f"\nFailed simulations ({len(failed_sims)}): {failed_sims}")

    # Save preprocessed data for reference
    output_path = Path(output_dir)
    data.to_csv(output_path / 'study4_risk_preprocessed_data.csv', index=False)
    print(f"\nPreprocessed data saved to {output_path / 'study4_risk_preprocessed_data.csv'}")

    print("\n" + "="*80)
    print("RISK SIMULATION COMPLETE!")
    print("\nNext steps:")
    print("1. Run study_4_risk_behavioral_analysis.py for validation analysis")
    print(f"2. Results are saved in {output_dir}/ directory")
    print("3. Use unified_behavioral_analysis.py for cross-scenario comparison")
    print("="*80)

    if args.use_lightning:
        safe_print("Exporting Agent Lightning telemetry artifacts...", "INFO")
        for model, manager in lightning_managers.items():
            suffix = f"{model}_temp{temperature}"
            manager.export_artifacts(suffix=suffix)
            manager.close()

if __name__ == "__main__":
    main()