# run.py
#!/usr/bin/env python
"""Entry point for running the application"""

import os
import sys
import argparse
from backend.app import create_app
from backend.models.ml_model import PlacementPredictor
from backend.data.data_processor import DataProcessor

def train_model(data_path=None):
    """Train the ML model"""
    print("=" * 50)
    print("Training Placement Prediction Model")
    print("=" * 50)
    
    # Initialize
    predictor = PlacementPredictor()
    processor = DataProcessor()
    
    # Load data
    if data_path and os.path.exists(data_path):
        print(f"Loading data from {data_path}")
        data = processor.load_data(data_path)
    else:
        print("Generating sample data...")
        data = processor.generate_sample_data(1000)
        data_path = 'data/raw/sample_data.csv'
        os.makedirs('data/raw', exist_ok=True)
        data.to_csv(data_path, index=False)
        print(f"Sample data saved to {data_path}")
    
    # Train model
    print("\nTraining model...")
    metrics = predictor.train(data_path)
    
    print("\nModel Performance:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Save model
    os.makedirs('models', exist_ok=True)
    predictor.save_model('models/trained_model.pkl')
    print("\nModel saved to models/trained_model.pkl")
    
    # Feature importance
    if predictor.feature_importance is not None:
        print("\nTop 5 Important Features:")
        print(predictor.feature_importance.head(5).to_string(index=False))
    
    return metrics

def run_server(debug=True, host='0.0.0.0', port=5000):
    """Run the Flask server"""
    print("=" * 50)
    print("Starting Placement Readiness System")
    print("=" * 50)
    
    app = create_app()
    print(f"\nServer running at http://{host}:{port}")
    print("Press Ctrl+C to stop")
    
    app.run(debug=debug, host=host, port=port)

def test_prediction():
    """Test a sample prediction"""
    print("=" * 50)
    print("Testing Sample Prediction")
    print("=" * 50)
    
    # Load model
    predictor = PlacementPredictor()
    model_path = 'models/trained_model.pkl'
    
    if not os.path.exists(model_path):
        print("No trained model found. Please train the model first.")
        return
    
    predictor.load_model(model_path)
    
    # Sample student
    sample_student = {
        'student_id': 'TEST001',
        'coding_score': 85,
        'aptitude_score': 70,
        'communication_score': 75,
        'cgpa': 8.2,
        'projects': 3,
        'internships': 1,
        'certifications': 2,
        'attendance': 90,
        'backlogs': 0,
        'semester': 7,
        'branch': 'CS'
    }
    
    # Get prediction
    from backend.models.skill_analyzer import SkillAnalyzer
    from backend.models.recommendation import RecommendationEngine
    
    analyzer = SkillAnalyzer()
    recommender = RecommendationEngine()
    
    prediction = predictor.predict(sample_student)
    score = analyzer.calculate_student_score(sample_student)
    strengths = analyzer.identify_strengths(sample_student)
    weaknesses = analyzer.identify_weaknesses(sample_student)
    recommendations = recommender.generate_recommendations(weaknesses, sample_student)
    
    print(f"\nStudent ID: {sample_student['student_id']}")
    print(f"Overall Score: {score}")
    print(f"Placement Prediction: {prediction['placement_prediction']}")
    print(f"Confidence: {prediction['confidence_score']:.2%}")
    
    print("\nStrengths:")
    for s in strengths:
        print(f"  - {s['skill']}: {s['level']} ({s['percentile']:.1f}%)")
    
    print("\nAreas for Improvement:")
    for w in weaknesses:
        print(f"  - {w['skill']}: {w['gap']} point gap ({w['urgency']})")
    
    print("\nRecommendations:")
    for action in recommendations.get('immediate_actions', [])[:2]:
        print(f"  - {action['action']}")

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Placement Readiness System')
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the model')
    train_parser.add_argument('--data', help='Path to training data CSV')
    
    # Run command
    run_parser = subparsers.add_parser('run', help='Run the server')
    run_parser.add_argument('--debug', action='store_true', help='Run in debug mode')
    run_parser.add_argument('--host', default='0.0.0.0', help='Host to bind to')
    run_parser.add_argument('--port', type=int, default=5000, help='Port to bind to')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Test a sample prediction')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_model(args.data)
    elif args.command == 'run':
        run_server(debug=args.debug, host=args.host, port=args.port)
    elif args.command == 'test':
        test_prediction()
    else:
        parser.print_help()

if __name__ == '__main__':
    main()