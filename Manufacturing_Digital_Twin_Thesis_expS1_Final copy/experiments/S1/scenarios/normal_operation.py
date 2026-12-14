

import simpy


def _start_job_generation(
    env: simpy.Environment,
    job_generator,
    initial_delay: float,
):
  

    if initial_delay < 0:
        raise ValueError("initial_delay cannot be negative.")

    if initial_delay > 0:
        yield env.timeout(initial_delay)

    yield env.process(job_generator.generate_jobs())


def start_normal_operation(
    env: simpy.Environment,
    job_generator,
    initial_delay: float = 0.0,
):
   

    if job_generator is None:
        raise ValueError("job_generator must not be None.")

    return env.process(
        _start_job_generation(
            env=env,
            job_generator=job_generator,
            initial_delay=initial_delay,
        )
    )
