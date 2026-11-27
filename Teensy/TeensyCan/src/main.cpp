#include <Arduino.h>
#include <math.h>
#include "RobStrideCan.h"
#include "CommsBridge.h"

#define MOCK_MODE 0

RobStrideCan motor;
CommsBridge  comms;

uint32_t last_can_send_us  = 0;
uint32_t last_host_sync_ms = 0;

bool     pos_initialized     = false;
bool     targets_initialized = false;
uint32_t healthy_since_ms    = 0;

float prev_raw_pos[RobStrideCan::MAX_MOTORS]  = {0.0f};
float unwrapped_pos[RobStrideCan::MAX_MOTORS] = {0.0f};

// Startup homing rate limiter and gains
constexpr float HOMING_SPEED_RAD_S = 0.5f;   // Initialization speed
constexpr float CONTROL_DT         = 0.002f; // 500 Hz
constexpr float HOMING_KP          = 10.0f;
constexpr float NORMAL_KP          = 25.0f;

bool  host_connected                             = false;
bool  homing_done[RobStrideCan::MAX_MOTORS]      = {false};
bool  setpoint_init[RobStrideCan::MAX_MOTORS]    = {false};
float current_setpoint[RobStrideCan::MAX_MOTORS] = {0.0f};

static float wrapDelta(float d) {
    return remainderf(d, 2.0f * M_PI);
}

void updateUnwrappedPositions() {
    if (!motor.isHealthy()) {
        healthy_since_ms = 0;
        return;
    }

    if (healthy_since_ms == 0) {
        healthy_since_ms = millis();
    }

    if (!pos_initialized) {
        if (millis() - healthy_since_ms < 30) return;

        for (uint8_t id = 1; id <= RobStrideCan::ACTIVE_MOTORS; id++) {
            float raw = motor.getFeedback(id).position;
            prev_raw_pos[id - 1]  = raw;
            unwrapped_pos[id - 1] = wrapDelta(raw);
        }
        pos_initialized = true;
        return;
    }

    for (uint8_t id = 1; id <= RobStrideCan::ACTIVE_MOTORS; id++) {
        float raw   = motor.getFeedback(id).position;
        float delta = wrapDelta(raw - prev_raw_pos[id - 1]);
        unwrapped_pos[id - 1] += delta;
        prev_raw_pos[id - 1]   = raw;
    }
}

void setup() {
    pinMode(LED_BUILTIN, OUTPUT);

#if !MOCK_MODE
    motor.default_kp = NORMAL_KP;
    motor.default_kd = 0.8f;
    motor.setup();

    uint32_t start_wait = millis();
    while (millis() - start_wait < 300) {
        for (uint8_t id = 1; id <= RobStrideCan::ACTIVE_MOTORS; id++) {
            motor.pollFeedback(id);
        }
        motor.update();
        delay(2);
    }
#endif

    comms.setup(1000000);
}

void loop() {
#if !MOCK_MODE
    motor.update();
    updateUnwrappedPositions();

    // Mark targets as host-controlled once a valid command packet arrives
    if (comms.receiveCommand()) {
        targets_initialized = true;
        host_connected      = true;
    }

    // 500 Hz control loop
    uint32_t current_us = micros();
    if (current_us - last_can_send_us >= 2000) {
        last_can_send_us = current_us;

        if (pos_initialized && motor.isHealthy()) {
            // Latch initial boot angles so motors hold still until host sends commands
            if (!targets_initialized) {
                for (uint8_t id = 1; id <= RobStrideCan::ACTIVE_MOTORS; id++) {
                    comms.cmd.target_positions[id - 1] = unwrapped_pos[id - 1];
                }
                targets_initialized = true;
            }

            for (uint8_t id = 1; id <= RobStrideCan::ACTIVE_MOTORS; id++) {
                uint8_t idx     = id - 1;
                float   desired = comms.cmd.target_positions[idx];

                // Latch initial setpoint once unwrapped position is valid
                if (!setpoint_init[idx]) {
                    current_setpoint[idx] = unwrapped_pos[idx];
                    setpoint_init[idx]    = true;
                }

                // Slew-rate limit setpoint with reduced stiffness until it catches up to host target
                if (!homing_done[idx]) {
                    float max_step = HOMING_SPEED_RAD_S * CONTROL_DT;
                    float diff     = desired - current_setpoint[idx];

                    if (fabsf(diff) <= max_step) {
                        current_setpoint[idx] = desired;
                        if (host_connected) {
                            homing_done[idx] = true;
                        }
                    } else {
                        current_setpoint[idx] += (diff > 0.0f) ? max_step : -max_step;
                    }

                    motor.default_kp = HOMING_KP;
                } else {
                    current_setpoint[idx] = desired;
                    motor.default_kp      = NORMAL_KP;
                }

                // Project desired unwrapped angle back into the motor's raw encoder frame
                float error        = current_setpoint[idx] - unwrapped_pos[idx];
                float motor_target = prev_raw_pos[idx] + error;
                motor.setTargetPosition(id, motor_target);
            }
        }
        else {
            // Re-enable and poll with zero gain if feedback drops out
            static uint32_t last_retry = 0;
            if (current_us - last_retry > 500000) {
                motor.enableAll();
                for (uint8_t id = 1; id <= RobStrideCan::ACTIVE_MOTORS; id++) {
                    motor.pollFeedback(id);
                }
                last_retry = current_us;
            }
        }
    }

    // 100 Hz host telemetry
    uint32_t current_ms = millis();
    if (current_ms - last_host_sync_ms >= 10) {
        last_host_sync_ms = current_ms;
        comms.sendTelemetry(motor, unwrapped_pos);
    }

#else
    comms.receiveCommand();
    uint32_t current_ms = millis();
    if (current_ms - last_host_sync_ms >= 10) {
        last_host_sync_ms = current_ms;
        comms.telem.is_healthy = 1;
        for (uint8_t i = 0; i < RobStrideCan::ACTIVE_MOTORS; i++) {
            comms.telem.positions[i]  = comms.cmd.target_positions[i];
            comms.telem.velocities[i] = 0.0f;
            comms.telem.torques[i]    = 0.0f;
        }
        Serial.write((uint8_t*)&comms.telem, sizeof(ObservationTelemetry));
    }
#endif
}