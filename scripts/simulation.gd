extends Node

@export var port: int = 4242

@export var stuck_timeout: float = 5.0
@export var upside_down_threshold: float = -0.5

var server := TCPServer.new()
var peer: StreamPeerTCP
var input_buffer := ""

var initial_transform: Transform3D
var pending_step := false

@export var car_scene: PackedScene
@export var car_count := 64

var cars: Array[RigidBody3D] = []
var initial_transforms: Array[Transform3D] = []
@export var stuck_check_interval: float = 0.5
@export var stuck_distance_threshold: float = 0.5

var stuck_timers: Array[float] = []
var stuck_check_timers: Array[float] = []
var stuck_check_positions: Array[Vector3] = []

var car_done: Array[bool] = []

@export var episode_duration: float = 5.0

var episode_timer: float = 0.0
var episode_running: bool = false

@export var target_position: Vector3 = Vector3(30, 0, 30)
@export var raycast_distance: float = 50.0

var ray_directions := [

	# Horizontal
	Vector3.FORWARD,
	Vector3(1, 0, -1).normalized(),
	Vector3.RIGHT,
	Vector3(1, 0, 1).normalized(),
	Vector3.BACK,
	Vector3(-1, 0, 1).normalized(),
	Vector3.LEFT,
	Vector3(-1, 0, -1).normalized(),

	# Vertical
	Vector3.UP,
	Vector3.DOWN,

	# Diagonal vertical
	Vector3(0, 1, -1).normalized(),  # Forward-up
	Vector3(0, -1, -1).normalized(), # Forward-down
	Vector3(0, 1, 1).normalized(),   # Backward-up
	Vector3(0, -1, 1).normalized()  # Backward-down
]

var goal_spotlight: SpotLight3D

func _ready() -> void:
	spawn_cars()
	create_goal()

	var error = server.listen(port, "127.0.0.1")

	if error != OK:
		push_error("Could not start TCP server")

func create_goal() -> void:

	goal_spotlight = SpotLight3D.new()

	add_child(goal_spotlight)

	goal_spotlight.global_position = target_position + Vector3(0, 15, 0)

	# Point downward
	goal_spotlight.rotation_degrees = Vector3.ZERO

	# Spotlight settings
	goal_spotlight.light_color = Color(0.4, 0.8, 1.0)
	goal_spotlight.light_energy = 5.0
	goal_spotlight.spot_range = 30.0
	goal_spotlight.spot_angle = 30.0

	goal_spotlight.shadow_enabled = true

func spawn_cars() -> void:
	if car_scene == null:
		push_error("Car scene has not been assigned!")
		return

	for i in range(car_count):
		var new_car := car_scene.instantiate() as RigidBody3D

		add_child(new_car)

		new_car.global_position = Vector3(0, 2.0, 0)

		cars.append(new_car)
		initial_transforms.append(new_car.global_transform)
		stuck_timers.append(0.0)
		stuck_check_timers.append(0.0)
		stuck_check_positions.append(new_car.global_position)

		car_done.append(false)

func _process(_delta: float) -> void:
	if peer == null and server.is_connection_available():
		peer = server.take_connection()
		input_buffer = ""
		print("Python connected!")

	if peer == null:
		return

	peer.poll()

	if peer.get_status() != StreamPeerTCP.STATUS_CONNECTED:
		peer = null
		pending_step = false
		return

	var available := peer.get_available_bytes()

	if available > 0:
		var result = peer.get_data(available)

		if result[0] == OK:
			input_buffer += result[1].get_string_from_utf8()

	while input_buffer.contains("\n"):
		var newline_index := input_buffer.find("\n")
		var line := input_buffer.substr(0, newline_index).strip_edges()
		input_buffer = input_buffer.substr(newline_index + 1)

		if not line.is_empty():
			handle_command(line)

func _physics_process(delta: float) -> void:

	if not episode_running:
		return

	episode_timer += delta

	for i in range(cars.size()):

		if car_done[i]:
			continue

		var current_car = cars[i]

		# Check if car has fallen off the map
		var crashed: float = (
			current_car.global_position.y < -2.0
		)

		stuck_check_timers[i] += delta

		if stuck_check_timers[i] >= stuck_check_interval:

			var distance_moved = current_car.global_position.distance_to(
				stuck_check_positions[i]
			)

			if distance_moved < stuck_distance_threshold:
				stuck_timers[i] += stuck_check_timers[i]
			else:
				stuck_timers[i] = 0.0

			stuck_check_positions[i] = current_car.global_position
			stuck_check_timers[i] = 0.0

		var stuck := stuck_timers[i] >= stuck_timeout

		if crashed or stuck:

			car_done[i] = true
			current_car.freeze = true

	# End episode after 5 seconds
	if episode_timer >= episode_duration:

		finish_episode()

func finish_episode() -> void:

	episode_running = false

	var observations: Array = []
	var rewards: Array = []
	var dones: Array = []

	for i in range(cars.size()):

		var current_car = cars[i]

		var reward := calculate_reward(current_car)

		# Punish failed cars
		if car_done[i]:
			reward -= 10.0

		observations.append(get_observation(current_car))
		rewards.append(reward)

		dones.append(car_done[i])

	send_response({
		"observations": observations,
		"rewards": rewards,
		"dones": dones,
		"episode_finished": true
	})

	for i in range(cars.size()):
		reset_car(i)

	# Reset episode timer
	episode_timer = 0.0

func handle_command(line: String) -> void:
	if pending_step:
		send_response({"error": "Previous step still running"})
		return

	var message = JSON.parse_string(line)

	if not message is Dictionary:
		send_response({"error": "Invalid JSON command"})
		return

	match message.get("cmd", ""):

		"step_batch":

			if episode_running:
				send_response({"error": "Episode already running"})
				return

			var actions = message.get("actions", [])

			if not actions is Array or actions.size() != cars.size():
				send_response({"error": "Expected one action per car"})
				return

			for i in range(cars.size()):

				if not actions[i] is Dictionary:
					send_response({"error": "Invalid action"})
					return

			for i in range(cars.size()):

				if not car_done[i]:
					cars[i].call("set_ai_action", actions[i])

			episode_timer = 0.0
			episode_running = true

		"observe_batch":
			var observations: Array = []

			for current_car in cars:
				observations.append(get_observation(current_car))

			send_response({
				"observations": observations
			})

		"reset_batch":
			for i in range(cars.size()):
				reset_car(i)

			var observations: Array = []

			for current_car in cars:
				observations.append(get_observation(current_car))

			send_response({
				"observations": observations
			})

		"reset_indices":
			var indices = message.get("indices", [])

			for index in indices:
				if index is int and index >= 0 and index < cars.size():
					reset_car(index)

			call_deferred("_send_reset_observations")

		_:
			send_response({"error": "Unknown command"})


func _send_reset_observations() -> void:
	await get_tree().physics_frame

	var observations: Array = []

	for current_car in cars:
		observations.append(get_observation(current_car))

	send_response({
		"observations": observations
	})

func reset_car(index: int) -> void:
	if index < 0 or index >= cars.size():
		return

	cars[index].reset_car(initial_transforms[index])

	stuck_timers[index] = 0.0
	stuck_check_timers[index] = 0.0
	stuck_check_positions[index] = cars[index].global_position

	car_done[index] = false

func get_observation(current_car: RigidBody3D) -> Dictionary:

	var up_direction := current_car.global_transform.basis.y.normalized()

	var local_velocity := (
		current_car.global_transform.basis.inverse()
		* current_car.linear_velocity
	)

	var goal_direction = (
		target_position - current_car.global_position
	)

	var goal_distance = goal_direction.length()

	var local_goal_direction = (
		current_car.global_transform.basis.inverse()
		* goal_direction.normalized()
	)

	return {
		"position": vector_to_array(current_car.global_position),
		"velocity": vector_to_array(current_car.linear_velocity),
		"local_velocity": vector_to_array(local_velocity),
		"rotation": vector_to_array(current_car.global_rotation),
		"angular_velocity": vector_to_array(current_car.angular_velocity),
		"up_direction": vector_to_array(up_direction),
		"altitude_error": current_car.global_position.y - target_height,

		"goal_position": vector_to_array(target_position),
		"goal_direction": vector_to_array(goal_direction),
		"local_goal_direction": vector_to_array(local_goal_direction),
		"goal_distance": goal_distance,

		"surroundings": get_surroundings(current_car)
	}

func get_surroundings(current_car: RigidBody3D) -> Array:

	var results: Array = []

	var space_state = current_car.get_world_3d().direct_space_state

	for direction in ray_directions:

		var world_direction = (
			current_car.global_transform.basis
			* direction
		).normalized()

		var origin = current_car.global_position

		var end = origin + world_direction * raycast_distance

		var query = PhysicsRayQueryParameters3D.create(
			origin,
			end
		)

		query.exclude = [current_car.get_rid()]

		var hit = space_state.intersect_ray(query)

		if hit.is_empty():

			results.append(raycast_distance)

		else:

			var distance = origin.distance_to(hit.position)

			results.append(distance)

	return results

func eliminate_car(body: RigidBody3D) -> void:

	var index: int = cars.find(body)

	if index == -1:
		return

	if car_done[index]:
		return

	car_done[index] = true

	body.freeze = true

func vector_to_array(v: Vector3) -> Array:
	return [v.x, v.y, v.z]


func send_response(data: Dictionary) -> void:
	if peer == null:
		return

	var json := JSON.stringify(data) + "\n"
	peer.put_data(json.to_utf8_buffer())
	

@export var target_height: float = 10.0

func calculate_reward(current_car: RigidBody3D) -> float:

	var height_error = abs(
		current_car.global_position.y - target_height
	)

	var up_direction = current_car.global_transform.basis.y.normalized()
	var upright_score = up_direction.dot(Vector3.UP)

	var vertical_speed = abs(current_car.linear_velocity.y)

	var goal_distance = current_car.global_position.distance_to(
		target_position
	)

	var goal_reward = -goal_distance * 0.1

	var reward := 1.0

	reward += goal_reward
	reward -= height_error * 0.1
	reward -= vertical_speed * 0.02
	reward -= (1.0 - upright_score) * 0.5

	if goal_distance < 2.0:
		reward += 20.0

	return reward
