
extends RigidBody3D

@export_group("Vehicle Physics")

@export var vehicle_mass: float = 120.0
@export var engine_force: float = 12000.0
@export var steering_force: float = 5000.0
@export var brake_force: float = 9000.0

@export_group("Aerodynamics")

@export var air_density: float = 1.225
@export var drag_coefficient: float = 0.8
@export var frontal_area: float = 2.5
@export var angular_drag: float = 0.5

@export_group("Thrusters")

@export var thruster_force: float = 4500.0

var thrusters := {}

var ai_control := false

var ai_action := {
	"throttle": 0.0,
	"brake": 0.0,
	"steering": 0.0,
	"rear_left": 0.0,
	"rear_right": 0.0,
	"bottom_rear_left": 0.0,
	"bottom_rear_right": 0.0,
	"bottom_front_left": 0.0,
	"bottom_front_right": 0.0,
	"side_left": 0.0,
	"side_right": 0.0
}

var booster_power := {
	"rear_left": 0.0,
	"rear_right": 0.0,
	"bottom_rear_left": 0.0,
	"bottom_rear_right": 0.0,
	"bottom_front_left": 0.0,
	"bottom_front_right": 0.0,
	"side_left": 0.0,
	"side_right": 0.0
}

var thruster_names := {
	"RL": "rear_left",
	"RR": "rear_right",
	"BRL": "bottom_rear_left",
	"BRR": "bottom_rear_right",
	"BFL": "bottom_front_left",
	"BFR": "bottom_front_right",
	"SL": "side_left",
	"SR": "side_right"
}

func _ready() -> void:
	mass = vehicle_mass
	gravity_scale = 1.0
	linear_damp = 0.0
	angular_damp = angular_drag

	var thruster_parent = $Thrusters

	for child in thruster_parent.get_children():
		if child is Marker3D:
			child.vehicle = self
			child.max_force = thruster_force
			thrusters[child.name] = child


func set_ai_action(action: Dictionary) -> void:

	ai_control = true

	ai_action["steering"] = clampf(
		float(action.get("steering", 0.0)),
		-1.0,
		1.0
	)

	for key in ai_action:
		if key == "steering":
			continue

		ai_action[key] = clampf(
			float(action.get(key, 0.0)),
			0.0,
			1.0
		)


func use_keyboard_control() -> void:
	ai_control = false


func _physics_process(_delta: float) -> void:
	handle_driving()
	handle_thrusters()
	apply_aerodynamic_drag()

func handle_driving() -> void:
	var throttle: float
	var steering: float
	var braking: float

	if ai_control:
		throttle = float(ai_action.get("throttle", 0.0))
		steering = float(ai_action.get("steering", 0.0))
		braking = float(ai_action.get("brake", 0.0))
	else:
		throttle = Input.get_axis("reverse", "accelerate")
		steering = Input.get_axis("steer_right", "steer_left")
		braking = Input.get_action_strength("brake")

	var forward := -global_transform.basis.z

	apply_central_force(forward * throttle * engine_force)

	if braking > 0.0:
		var horizontal_velocity := Vector3(
			linear_velocity.x,
			0.0,
			linear_velocity.z
		)

		if horizontal_velocity.length() > 0.1:
			var brake_direction := -horizontal_velocity.normalized()

			apply_central_force(
				brake_direction * brake_force * braking
			)

	apply_steering(steering)

func handle_thrusters() -> void:
	for node_name in thrusters:
		var action_name: String = thruster_names.get(node_name, "")

		if action_name == "":
			continue

		var power: float

		if ai_control:
			power = float(ai_action.get(action_name, 0.0))
		else:
			power = get_keyboard_booster_power(action_name)

		power = clampf(power, 0.0, 1.0)

		var thruster = thrusters[node_name]
		thruster.power = power
		thruster.apply_thrust()

func apply_aerodynamic_drag() -> void:
	var velocity := linear_velocity
	var speed := velocity.length()

	if speed < 0.01:
		return

	var drag_magnitude:float = (
		0.5
		* air_density
		* drag_coefficient
		* frontal_area
		* speed * speed
	)

	var drag_force := -velocity.normalized() * drag_magnitude

	apply_central_force(drag_force)

func apply_steering(steering: float) -> void:
	var speed := linear_velocity.length()

	var speed_factor := 1.0 / (1.0 + speed * 0.05)

	var torque := steering * steering_force * speed_factor

	var local_up := global_transform.basis.y
	apply_torque(local_up * torque)

func get_keyboard_booster_power(action_name: String) -> float:
	match action_name:
		"rear_left":
			return Input.get_action_strength("thruster_rl")
		"rear_right":
			return Input.get_action_strength("thruster_rr")
		"bottom_rear_left":
			return Input.get_action_strength("thruster_brl")
		"bottom_rear_right":
			return Input.get_action_strength("thruster_brr")
		"bottom_front_left":
			return Input.get_action_strength("thruster_bfl")
		"bottom_front_right":
			return Input.get_action_strength("thruster_bfr")
		"side_left":
			return Input.get_action_strength("thruster_sl")
		"side_right":
			return Input.get_action_strength("thruster_sr")
	return 0.0
	

func reset_car(start_transform: Transform3D) -> void:
	freeze = true
	sleeping = true

	linear_velocity = Vector3.ZERO
	angular_velocity = Vector3.ZERO
	constant_force = Vector3.ZERO
	constant_torque = Vector3.ZERO

	global_transform = start_transform

	ai_control = true

	for key in ai_action:
		ai_action[key] = 0.0

	for key in booster_power:
		booster_power[key] = 0.0

	for thruster in thrusters.values():
		thruster.power = 0.0

	PhysicsServer3D.body_set_state(
		get_rid(),
		PhysicsServer3D.BODY_STATE_TRANSFORM,
		start_transform
	)

	linear_velocity = Vector3.ZERO
	angular_velocity = Vector3.ZERO

	reset_physics_interpolation()
