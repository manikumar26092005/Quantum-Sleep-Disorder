from django.test import Client, TestCase
from django.urls import reverse

from .models import UserRegistrationModel


class PaperWorkspaceTests(TestCase):
    def setUp(self):
        self.user = UserRegistrationModel.objects.create(
            name='Research User', loginid='researcher', password='Password1', mobile='9876543210',
            email='research@example.com', locality='Central', address='One Research Road', city='Chennai',
            state='Tamil Nadu', status='activated')
        self.client = Client()
        session = self.client.session
        session.update({'id': self.user.id, 'loggeduser': self.user.name, 'loginid': self.user.loginid})
        session.save()

    def test_paper_module_pages_render_for_authenticated_user(self):
        for name in ('ClassicalPreprocessing', 'QuantumFeatureEncoding', 'ClassicalLearningModule'):
            response = self.client.get(reverse(name))
            self.assertEqual(response.status_code, 200)
            self.assertContains(response, 'Hybrid Quantum-Classical Learning')

    def test_paper_module_pages_require_session(self):
        anonymous = Client()
        for name in ('ClassicalPreprocessing', 'QuantumFeatureEncoding', 'ClassicalLearningModule', 'ExperimentalStudy'):
            self.assertRedirects(anonymous.get(reverse(name)), reverse('UserLogin'))

    def test_classical_preprocessing_generates_processed_features(self):
        response = self.client.post(reverse('ClassicalPreprocessing'), {
            'feature_values': '3,8,5,2,7,4'
        })
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Processed features')
        self.assertContains(response, 'z-score')

    def test_quantum_and_classical_modules_use_preprocessed_features(self):
        self.client.post(reverse('ClassicalPreprocessing'), {'feature_values': '4,6,3,5,7,2'})
        quantum_response = self.client.post(reverse('QuantumFeatureEncoding'), {'quantum_depth': '4'})
        self.assertEqual(quantum_response.status_code, 200)
        self.assertContains(quantum_response, 'Encoded quantum descriptors')
        learning_response = self.client.post(reverse('ClassicalLearningModule'), {'decision_threshold': '0.65'})
        self.assertEqual(learning_response.status_code, 200)
        self.assertContains(learning_response, 'Prediction outcome')

    def test_experimental_study_renders_paper_metrics(self):
        response = self.client.post(reverse('ExperimentalStudy'), {'dataset': 'wdbc'})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Breast Cancer Wisconsin Diagnostic')
        self.assertContains(response, '97.7%')
