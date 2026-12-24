
extends Marker3D

@export var max_force: float = 3000.0

var power: float = 0.0
var vehicle: RigidBody3D

func apply_thrust() -> void:
	if vehicle == null:
		return

	var thrust_direction := global_transform.basis.y

	var force := thrust_direction * max_force * power

	vehicle.apply_force(force, global_position - vehicle.global_position)
