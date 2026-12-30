import csv
import logging
import math
from functools import wraps
from pathlib import Path

from django.contrib import messages
from django.conf import settings
from django.shortcuts import redirect, render

from .forms import UserRegistrationForm
from .models import UserRegistrationModel

logger = logging.getLogger(__name__)


def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            user = form.save()
            logger.info('User registration created loginid=%s email=%s status=%s', user.loginid, user.email, user.status)
            messages.success(request, 'You have been successfully registered')
            form = UserRegistrationForm()
            return render(request, 'UserRegistrations.html', {'form': form})
        messages.success(request, 'Email or Mobile Already Existed')
        logger.warning('User registration validation failed errors=%s', form.errors.as_json())
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})


def UserLoginCheck(request):
    if request.method == 'POST':
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        logger.info('User login attempt loginid=%s', loginid)
        try:
            check = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            status = check.status
            if status == 'activated':
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                logger.info('User login successful loginid=%s user_id=%s', loginid, check.id)
                return redirect('UserHome')
            logger.warning('User login blocked inactive account loginid=%s status=%s', loginid, status)
            messages.success(request, 'Your account is not activated yet')
            return render(request, 'UserLogin.html')
        except UserRegistrationModel.DoesNotExist:
            logger.warning('User login failed invalid credentials loginid=%s', loginid)
        except Exception:
            logger.exception('Unexpected user login error loginid=%s', loginid)
        messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})


def _current_user(request):
    user_id = request.session.get('id')
    return UserRegistrationModel.objects.filter(id=user_id, status='activated').first() if user_id else None


def user_session_required(view):
    @wraps(view)
    def wrapped(request, *args, **kwargs):
        if not _current_user(request):
            messages.info(request, 'Please log in to explore the hybrid quantum-classical research workspace.')
            return redirect('UserLogin')
        return view(request, *args, **kwargs)
    return wrapped


@user_session_required
def UserHome(request):
    _ = _current_user(request)
    return render(request, 'users/UserHomePage.html', {
        'paper_title': 'A Novel Hybrid Quantum-Classical Machine Learning Paradigm',
        'module_count': 3,
    })

